import importlib
import json
import sys
import time
import urllib.request
from pathlib import Path

from backend.motion.rsi_engine import load_rsi_memory, save_rsi_memory


def _call_gemini_interactions(api_key: str, inputs: list, schema: dict) -> tuple[dict, str]:
    importlib.invalidate_caches()
    if "google" in sys.modules:
        try:
            importlib.reload(sys.modules["google"])
        except Exception:
            pass
    models = ["gemini-3.5-flash-lite", "gemini-4-hydrogen", "gemini-3.1-flash-lite", "gemini-4-carbon"]
    last_err = None
    try:
        import google.genai as genai
        client = genai.Client(api_key=api_key, http_options={"timeout": 35000, "retry_options": {"attempts": 1}})
        for model_name in models:
            try:
                interaction = client.interactions.create(
                    model=model_name,
                    input=inputs,
                    response_format={"type": "text", "mime_type": "application/json", "schema": schema},
                    store=False,
                )
                return json.loads(interaction.output_text or "{}"), model_name
            except Exception as exc:
                last_err = exc
                msg = str(exc).lower()
                if any(k in msg for k in ("503", "429", "404", "403", "unavailable", "high demand", "overloaded", "resource_exhausted", "not_found", "permission", "quota")):
                    continue
                raise
        raise last_err
    except ImportError:
        for model_name in models:
            try:
                req_body = json.dumps({
                    "model": model_name,
                    "input": inputs,
                    "response_format": {"type": "text", "mime_type": "application/json", "schema": schema},
                    "store": False,
                }).encode("utf-8")
                req = urllib.request.Request(
                    "https://generativelanguage.googleapis.com/v1/interactions",
                    data=req_body,
                    headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=45) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                for step in reversed(data.get("steps") or []):
                    if step.get("type") == "model_output":
                        texts = [c.get("text", "") for c in (step.get("content") or []) if c.get("type") == "text"]
                        if texts:
                            return json.loads("".join(texts)), model_name
                return {}, model_name
            except Exception as exc:
                last_err = exc
                msg = str(exc).lower()
                if any(k in msg for k in ("503", "429", "unavailable", "high demand")):
                    continue
                raise
        raise last_err


def _run_gemini_vision_learn(
    pkg_name: str,
    pkg_dir: Path,
    pkg_doc: dict,
    saved_imgs: list,
    api_key: str,
    profile_key: str = "",
    rsi_memory_file: Path | None = None,
):
    flags_summary = json.dumps(pkg_doc.get("flagged_frames", [])[:20], ensure_ascii=False)
    scene_name = pkg_doc.get("scene", "unknown")
    prompt = (
        "Bạn là Kỹ sư QA Chuyển động 3D & Technical Animator chuyên sâu về Roblox R15 (Mocap Studio).\n"
        "Nhiệm vụ của bạn là đối chiếu chuỗi ảnh lưới liên tiếp theo thời gian giữa Video 2D gốc và Rig 3D R15 để:\n"
        "1) Chẩn đoán lỗi chuyển động bằng bằng chứng đa góc nhìn (không đoán mò).\n"
        "2) Tách bạch giữa \"vá tạm cho clip này\" (fixes) và \"sửa tận gốc mã nguồn\" (antigravity_prompt).\n\n"
        "=== DỮ LIỆU ĐẦU VÀO ===\n"
        f"- Tên cảnh: {scene_name}\n"
        f"- Gói dữ liệu: workspace_data/03_postprocess/{pkg_name}/\n"
        f"- Cảnh báo tự động hiện có: {flags_summary}\n"
        "- Bố cục mỗi ảnh (lưới 3 cột × 2 hàng):\n"
        "  * Hàng trên:\n"
        "    [1] Video 2D gốc + khung xương (Ground Truth tham chiếu)\n"
        "    [2] 3D Chính diện (so khớp silhouette 2D, độ nghiêng vai/hông, góc mở tay/chân)\n"
        "    [3] 3D Bên phải (+X) (soi chiều sâu Z, độ vươn tay trước/sau, độ gù/ngả lưng)\n"
        "  * Hàng dưới:\n"
        "    [4] 3D Bên trái (-X) (đối chứng chiều sâu Z bên còn lại, phát hiện tay/chân bị che khuất)\n"
        "    [5] 3D Từ trên xuống (+Y) (soi góc xoay yaw vai/hông, hướng cánh tay, khoảng cách Z giữa A1 và A2)\n"
        "    [6] 3D Góc thấp từ dưới lên (soi tiếp đất của bàn chân: lơ lửng/chìm sàn/trượt chân, gập gối, tay giơ cao)\n\n"
        "=== QUY TRÌNH KIỂM ĐỊNH 4 BƯỚC (BẮT BUỘC) ===\n"
        "Bước 1 — Đối chiếu Ground Truth [1] vs [2]: Phân biệt lỗi thật với hiệu ứng phối cảnh 2D (foreshortening). Không báo lỗi nếu [2] khớp với [1] chỉ vì tay hướng thẳng vào camera.\n"
        "Bước 2 — Kiểm tra chiều sâu & trục [3], [4], [5]: Soi tay đưa trước/sau sai trục Z, lưng ngả ngược, vai xoay lệch trục, khoảng cách Z giữa A1 và A2 bị dính hoặc tách quá xa.\n"
        "Bước 3 — Kiểm tra giải phẫu R15 & tiếp đất [6] + [2..5]: Soi khuỷu tay/đầu gối gãy ngược (hyperextension), tay xuyên thân (self-collision), cổ tay/vai vặn xoắn (gimbal lock/twist), chân lơ lửng hoặc chìm sàn.\n"
        "Bước 4 — Kiểm tra tính liên tục theo thời gian (Frame t vs Frame t+1): Soi hiện tượng giật cục (jitter), nhảy pose đột ngột (popping), lật khớp 180°, hoặc lỗi tracking nhảy sang nhân vật khác (ID swap giữa A1/A2).\n\n"
        "=== ÁNH XẠ LỖI → MODULE MÃ NGUỒN (DÙNG KHI VIẾT CHO ANTIGRAVITY) ===\n"
        "- `depth_fusion.py`: Sai chiều sâu Z, tay/chân bị che khuất (occlusion) khiến Z bị kéo tụt/nhảy vọt, lệch khoảng cách Z giữa A1 và A2.\n"
        "- `rig_solver.js`: Gãy ngược khuỷu tay/đầu gối, vặn xoắn khớp (twist/gimbal lock), góc xoay vai/hông/lưng sai hệ trục hoặc vượt giới hạn giải phẫu R15.\n"
        "- `arm_humanize.js`: Tay xuyên thân/đầu (self-collision), chuyển động cánh tay cứng đơ hoặc phản xạ sai tự nhiên.\n"
        "- `rsi_engine.py`: Rung giật tần số cao (jitter), nhảy khung hình đột ngột, bàn chân trượt/lơ lửng không bám mặt sàn (foot locking/grounding).\n"
        "- `server.py`: Lệch timestamp/frame sync, lỗi truyền hệ tọa độ hoặc sai thứ tự dữ liệu giữa các bước pipeline.\n\n"
        "=== NGUYÊN TẮC BẮT BUỘC ===\n"
        "1. CHỈ báo lỗi khi xác nhận được qua ít nhất 2 góc nhìn (ví dụ: [1] lệch [3] và [5]). Ghi rõ số góc [1]..[6] làm bằng chứng.\n"
        "2. Mọi nhận định phải gắn chính xác mốc thời gian `t=...s`, nhân vật (`A1` hoặc `A2`), và tên khớp R15 (`UpperTorso`, `LowerTorso`, `LeftUpperArm`, `LeftLowerArm`, `RightUpperArm`, `RightLowerArm`, `LeftUpperLeg`, `LeftLowerLeg`, `LeftFoot`, v.v.).\n"
        "3. Trong `antigravity_prompt`, CẤM viết chung chung kiểu \"cải thiện độ mượt\" hay \"sửa lại cho tự nhiên\". Phải chỉ rõ: File nào cần sửa → Điều kiện kích hoạt lỗi → Logic toán học/ràng buộc cần thêm (vd: clamp góc khuỷu 0°-145°, capsule collision thân-tay, anchor chiều sâu Z khi confidence thấp) → Tiêu chí nghiệm thu (Acceptance Criteria).\n"
        "4. Nếu một mốc trong cảnh báo tự động thực tế KHÔNG lỗi (false positive), ghi nhận rõ trong `summary` để tránh sửa thừa.\n"
        f"5. Trong mục (4) của `antigravity_prompt`, ghi rõ kiểm thử lại trên gói `{pkg_name}`.\n"
    )
    inputs = [{"type": "text", "text": prompt}]
    for s in saved_imgs[:14]:
        if not s.get("b64"):
            continue
        inputs.append({"type": "text", "text": f"Mốc t={float(s.get('t', 0)):.2f}s ({s.get('reason') or 'chuyển động'})"})
        inputs.append({"type": "image", "data": s["b64"], "mime_type": "image/png"})
    schema = {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "motion_diagnosis": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "t_range": {"type": "string"},
                        "actor": {"type": "string"},
                        "severity": {"type": "string", "enum": ["critical", "major", "minor"]},
                        "joints": {"type": "array", "items": {"type": "string"}},
                        "views_evidence": {"type": "array", "items": {"type": "integer"}},
                        "error_type": {
                            "type": "string",
                            "enum": ["depth_z_error", "hyperextension", "self_collision", "torso_tilt", "foot_floating", "jitter", "id_swap"],
                        },
                        "description": {"type": "string"},
                        "suspected_files": {"type": "array", "items": {"type": "string"}},
                        "root_cause": {"type": "string"},
                    },
                    "required": ["t_range", "actor", "severity", "joints", "views_evidence", "error_type", "description", "suspected_files", "root_cause"],
                },
            },
            "antigravity_prompt": {"type": "string"},
            "learned_rule": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "rule": {"type": "string"},
                        "target_file": {"type": "string"},
                    },
                    "required": ["pattern", "rule", "target_file"],
                },
            },
            "recommended_smooth": {
                "type": "object",
                "properties": {
                    "level": {"type": "string", "enum": ["none", "low", "medium", "high"]},
                    "cutoff_hint": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["level", "cutoff_hint", "reason"],
            },
            "fixes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "t_start": {"type": "number"},
                        "t_end": {"type": "number"},
                        "actor": {"type": "string"},
                        "joint": {"type": "string"},
                        "action": {
                            "type": "string",
                            "enum": ["clamp_angle", "offset_z", "ground_snap", "smooth_window", "prevent_clip"],
                        },
                        "note": {"type": "string"},
                    },
                    "required": ["t_start", "t_end", "actor", "joint", "action", "note"],
                },
            },
        },
        "required": ["summary", "motion_diagnosis", "antigravity_prompt", "learned_rule", "recommended_smooth", "fixes"],
    }
    parsed, used_model = _call_gemini_interactions(api_key=api_key, inputs=inputs, schema=schema)
    (pkg_dir / "vision_qa.json").write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
    raw_prompt = (parsed.get("antigravity_prompt") or "").strip()
    header = (
        f"[Báo lỗi từ Gemini Vision ({used_model}) — gói workspace_data/03_postprocess/{pkg_name}/]\n"
        f"Hãy đọc package.json, vision_qa.json và các ảnh 6 góc nhìn (2D, Chính diện, Phải, Trái, Trên, Dưới) trong workspace_data/03_postprocess/{pkg_name}/images/ rồi sửa tận gốc các lỗi sau:\n\n"
    )
    full_prompt = header + (raw_prompt or parsed.get("summary") or "Kiểm tra chuyển động 3D trong gói này.")
    prompt_path = pkg_dir / "antigravity_prompt.txt"
    prompt_path.write_text(full_prompt, encoding="utf-8")
    action_map = {
        "clamp_angle": "human_arms",
        "prevent_clip": "human_arms",
        "smooth_window": "smooth",
        "ground_snap": "straight_legs",
        "offset_z": "natural_motion",
    }
    studio_fixes = []
    for fx in (parsed.get("fixes") or []):
        actor_raw = str(fx.get("actor", "A1")).upper().strip()
        actor_idx = int(actor_raw[1:]) - 1 if actor_raw.startswith("A") and actor_raw[1:].isdigit() else (int(actor_raw) if actor_raw.isdigit() else 0)
        studio_fixes.append({
            "actor": max(0, actor_idx),
            "tStart": float(fx.get("t_start", 0.0)),
            "tEnd": float(fx.get("t_end", 0.0)),
            "action": action_map.get(str(fx.get("action", "")), "smooth"),
            "reason": f"[{fx.get('joint', '')}] {fx.get('note', '')}".strip(),
        })
    fixes_doc = {
        "package_name": pkg_name,
        "scene": scene_name,
        "summary": parsed.get("summary", "Gemini Vision QA chuyển động 3D"),
        "fixes": studio_fixes,
    }
    (pkg_dir / "fixes.json").write_text(json.dumps(fixes_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    if rsi_memory_file is not None:
        mem = load_rsi_memory(rsi_memory_file)
        lessons = mem.setdefault("vision_lessons", [])
        lessons.append({
            "ts": int(time.time()),
            "scene": scene_name,
            "profile_key": profile_key or "DEFAULT",
            "summary": parsed.get("summary", ""),
            "diagnosis": parsed.get("motion_diagnosis", []),
            "learned_rule": parsed.get("learned_rule", []),
        })
        mem["vision_lessons"] = lessons[-25:]
        mem["total_user_fixes"] = int(mem.get("total_user_fixes", 0)) + len(studio_fixes)
        level_to_smooth = {"none": 0.08, "low": 0.14, "medium": 0.24, "high": 0.36}
        rec_obj = parsed.get("recommended_smooth") or {}
        rec_sm = level_to_smooth.get(str(rec_obj.get("level", "")).lower()) if isinstance(rec_obj, dict) else None
        if rec_sm is not None:
            old_sm = float(mem.get("recommended_smooth", 0.15))
            mem["recommended_smooth"] = round(old_sm * 0.65 + rec_sm * 0.35, 3)
        save_rsi_memory(rsi_memory_file, mem)
    else:
        rec_obj = parsed.get("recommended_smooth") or {}
    diag_items = parsed.get("motion_diagnosis") or []
    return {
        "ok": True,
        "model": used_model,
        "package_name": pkg_name,
        "fix_file": f"{pkg_name}/fixes.json",
        "prompt_file": f"workspace_data/03_postprocess/{pkg_name}/antigravity_prompt.txt",
        "antigravity_prompt": full_prompt,
        "summary": parsed.get("summary", ""),
        "fixes": fixes_doc,
        "motion_diagnosis": diag_items,
        "diagnosis_count": len(diag_items),
        "learned_rule": parsed.get("learned_rule", []),
        "recommended_smooth": rec_obj,
    }
