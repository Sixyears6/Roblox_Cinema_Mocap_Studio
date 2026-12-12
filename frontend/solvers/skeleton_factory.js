import * as THREE from '../../vendor/three/build/three.module.js';
import rigConfig from '../../rig_config.json' with { type: 'json' };

const JOINT_KEYS = Object.keys(rigConfig.COMPACT_KEY_MAP);

export function createSkeletonHierarchy(ThreeNs = THREE, slotIndex = 0) {
  const T = ThreeNs;
  const bl = rigConfig.boneLengths;
  const root = new T.Group();
  root.position.set(0, bl.baseRootY, 0);
  root.visible = slotIndex === 0;

  const lowerTorso = new T.Group();
  lowerTorso.position.set(0, 0, 0);
  root.add(lowerTorso);

  const midTorso = new T.Group();
  midTorso.position.set(0, bl.midTorsoY, 0);
  lowerTorso.add(midTorso);

  const upperTorso = new T.Group();
  upperTorso.position.set(0, bl.upperTorsoY, 0);
  midTorso.add(upperTorso);

  const neck = new T.Group();
  neck.position.set(0, bl.neckY, 0);
  upperTorso.add(neck);

  const head = new T.Group();
  head.position.set(0, 0.0, 0);
  neck.add(head);

  const leftClavicle = new T.Group();
  leftClavicle.position.set(bl.clavicleOffset[0], bl.clavicleOffset[1], bl.clavicleOffset[2]);
  upperTorso.add(leftClavicle);

  const leftUpperArm = new T.Group();
  leftUpperArm.position.set(bl.upperArmRestOffset[0], bl.upperArmRestOffset[1], bl.upperArmRestOffset[2]);
  leftUpperArm.userData.restPos = [...bl.upperArmRestOffset];
  leftClavicle.add(leftUpperArm);

  const leftLowerArm = new T.Group();
  leftLowerArm.position.set(0, -bl.UPPER_ARM_LEN, 0);
  leftUpperArm.add(leftLowerArm);

  const leftHand = new T.Group();
  leftHand.position.set(0, -bl.LOWER_ARM_LEN, 0);
  leftLowerArm.add(leftHand);

  const rightClavicle = new T.Group();
  rightClavicle.position.set(-bl.clavicleOffset[0], bl.clavicleOffset[1], bl.clavicleOffset[2]);
  upperTorso.add(rightClavicle);

  const rightUpperArm = new T.Group();
  rightUpperArm.position.set(-bl.upperArmRestOffset[0], bl.upperArmRestOffset[1], bl.upperArmRestOffset[2]);
  rightUpperArm.userData.restPos = [-bl.upperArmRestOffset[0], bl.upperArmRestOffset[1], bl.upperArmRestOffset[2]];
  rightClavicle.add(rightUpperArm);

  const rightLowerArm = new T.Group();
  rightLowerArm.position.set(0, -bl.UPPER_ARM_LEN, 0);
  rightUpperArm.add(rightLowerArm);

  const rightHand = new T.Group();
  rightHand.position.set(0, -bl.LOWER_ARM_LEN, 0);
  rightLowerArm.add(rightHand);

  const leftUpperLeg = new T.Group();
  leftUpperLeg.position.set(bl.hipOffset[0], bl.hipOffset[1], bl.hipOffset[2]);
  lowerTorso.add(leftUpperLeg);

  const leftLowerLeg = new T.Group();
  leftLowerLeg.position.set(0, -bl.UPPER_LEG_LEN, 0);
  leftUpperLeg.add(leftLowerLeg);

  const leftFoot = new T.Group();
  leftFoot.position.set(0, -bl.LOWER_LEG_LEN, 0);
  leftLowerLeg.add(leftFoot);

  const rightUpperLeg = new T.Group();
  rightUpperLeg.position.set(-bl.hipOffset[0], bl.hipOffset[1], bl.hipOffset[2]);
  lowerTorso.add(rightUpperLeg);

  const rightLowerLeg = new T.Group();
  rightLowerLeg.position.set(0, -bl.UPPER_LEG_LEN, 0);
  rightUpperLeg.add(rightLowerLeg);

  const rightFoot = new T.Group();
  rightFoot.position.set(0, -bl.LOWER_LEG_LEN, 0);
  rightLowerLeg.add(rightFoot);

  const quats = {};
  const pose = { rootPos: [0, 0, 0] };
  for (const k of JOINT_KEYS) {
    quats[k] = new T.Quaternion();
    pose[k] = [0, 0, 0];
  }

  return {
    id: slotIndex,
    baseRootY: rigConfig.boneLengths.baseRootY,
    lastHip2dX: 0.5,
    active: slotIndex === 0,
    customNodes: [],
    clavLocL: [0, 0, 0],
    clavLocR: [0, 0, 0],
    rig: {
      root,
      lowerTorso,
      midTorso,
      upperTorso,
      neck,
      head,
      leftClavicle,
      leftUpperArm,
      leftLowerArm,
      leftHand,
      rightClavicle,
      rightUpperArm,
      rightLowerArm,
      rightHand,
      leftUpperLeg,
      leftLowerLeg,
      leftFoot,
      rightUpperLeg,
      rightLowerLeg,
      rightFoot,
      placeholderMeshes: [],
    },
    quats,
    pose,
  };
}

