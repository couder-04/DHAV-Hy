#!/usr/bin/env bash
# Clone the indexed repositories at the pinned commits into ./repos (all, or only the names given).
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p repos
want=" $* "
while IFS=$'\t' read -r name url commit; do
  [[ $# -gt 0 && "$want" != *" $name "* ]] && continue
  [[ -d "repos/$name" ]] && { echo "skip $name (exists)"; continue; }
  echo "== $name @ ${commit:0:10}"
  git init -q "repos/$name" && git -C "repos/$name" remote add origin "$url"
  git -C "repos/$name" fetch -q --depth 1 origin "$commit" && git -C "repos/$name" checkout -q FETCH_HEAD
done <<'EOF'
ABS	https://github.com/LeCAR-Lab/ABS	9b95329ffb823c15dead02be620ff96938e4d0a3
amp-rsl-rl	https://github.com/gbionics/amp-rsl-rl	465f1b476c6f647f31c660c4a80d3abd54738e88
awesome-limx	https://github.com/limxdynamics/awesome-limx	197ae2ef2b567c00f9589ed233c08213bdbcc17f
bam	https://github.com/Rhoban/bam	b9e11118e17fe8ec803d430202f6fcf31d57901e
constraints-as-terminations	https://github.com/Gepetto/constraints-as-terminations	5fc729b789a27d39bf95df1b58fbc32b794106ff
constraints-as-terminations-mjlab	https://github.com/Gepetto/constraints-as-terminations-mjlab	d60cba527acda5e80d0a9a8ccb7f0d68cd5a48ae
DreamWaQ_Go2W	https://github.com/ShengqianChen/DreamWaQ_Go2W	b64f7b90856fc71595870cb283ce29dd0f4d6f0f
dribblebot	https://github.com/Improbable-AI/dribblebot	8e743ac3ee14038bd48af3cde1b72eef03f881d0
extreme-parkour	https://github.com/chengxuxin/extreme-parkour	d2ffe27ba59a3229fad22a9fc94c38010bb1f519
Genesis	https://github.com/Genesis-Embodied-AI/Genesis	5f49cb3ab6cfd2d0ecf50e8e3eb4127cd21051bc
go2w-roll-control-mpc	https://github.com/meisman-ucb/go2w-roll-control-mpc	bcf79146c233e42d3bf57bb3791f6c8599473a5c
go2w-supermimic	https://github.com/uwvwko-zzz/go2w-supermimic	d4b5c8a82523fbc53d90973260403f493e449f36
HIMLoco	https://github.com/InternRobotics/HIMLoco	ef289acaa62795009363b7b819c9186690630441
HIMLoco-for-Go2W	https://github.com/TrackinBIT/HIMLoco-for-Go2W	011693738c61603c3f22f2bce755098dd36fa7eb
humanoid-gym	https://github.com/roboterax/humanoid-gym	ae46e201c85a2b17e7f2cea59a441dae7ea88a8f
IsaacGymEnvs	https://github.com/isaac-sim/IsaacGymEnvs	aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3
IsaacLab	https://github.com/isaac-sim/IsaacLab	5d410ae69be77f3b5fa707e7f4da0263d0b9f6c8
legged_gym	https://github.com/leggedrobotics/legged_gym	8fa29acc6fd1910c3d9659eef6310bdd301cde0a
LeggedLab	https://github.com/Hellod035/LeggedLab	708d90ba398697f759d4e4b38d237fdd266df782
limxdynamics	https://github.com/limxdynamics/limxdynamics	3ceab43f93df5844d0794b688eb2aa9860adf91d
loco-mujoco	https://github.com/robfiras/loco-mujoco	3921fedbca93876c0595c90c535b24ec08ff623d
LocomotionWithNP3O	https://github.com/zeonsunlightyu/LocomotionWithNP3O	50a8027c00eeedf19487d726f359561c9a6a0be7
LocoWheeledLegged	https://github.com/zhaozijie2022/LocoWheeledLegged	015b8230b1a21331ab6d2b054a2ef8f1e435db84
mjlab	https://github.com/mujocolab/mjlab	1b5c91c923ee4bc4159f3dce9cc85b52f88b6bd5
morphosymm-rsl-rl	https://github.com/iit-DLSLab/morphosymm-rsl-rl	a24938900499658ca6c4bb03311e15add4c5e82b
mujoco_playground	https://github.com/google-deepmind/mujoco_playground	9de993826d1a486f18aec4e8d3179e93ff64ed41
mujoco_warp	https://github.com/google-deepmind/mujoco_warp	eb81a03a18baf2e4c9414fe5ab60c2de9f9a47c5
parkour	https://github.com/ZiwenZhuang/parkour	5e1f4136f7fec9dac2741add63ca58d32090666f
perfectlyconstrained	https://github.com/leggedrobotics/perfectlyconstrained	0fbe4175ea205a271f85287abfd8048e5f7dd32a
quadruped-wheel-titatit-rl	https://github.com/DDTRobot/quadruped-wheel-titatit-rl	4ba7d2d72b96f2bf64efe793c49497feedf2e6de
quadruped_sim2sim	https://github.com/evronix/quadruped_sim2sim	99040173a6ec16efb56e236d57fd088fdd61484a
rapid-locomotion-rl	https://github.com/Improbable-AI/rapid-locomotion-rl	f5143ef940e934849c00284e34caf164d6ce7b6e
rl_sar	https://github.com/fan-ziqi/rl_sar	376d42c9b128f963ab08579762d5a216a976ce39
rl_training	https://github.com/DeepRoboticsLab/rl_training	9c0e710421b165a444b2c73e5a9d65ee3fafa299
robot_lab	https://github.com/fan-ziqi/robot_lab	26acb225aad129e222da7a34ba11f39e29b73e39
rsl_rl	https://github.com/leggedrobotics/rsl_rl	8945bdcbc364f388e14caebf547dbf302d89e491
rsl_rl_sac	https://github.com/leggedrobotics/rsl_rl_sac	e0d243aa6d3f8a7231783b7f3cefeaec1b4a5521
sdk_deploy	https://github.com/DeepRoboticsLab/sdk_deploy	20279073bc43522aa06b0abf611bb2daaa53d87d
spot-rl-example	https://github.com/boston-dynamics/spot-rl-example	3572c194b70a960294809c7cb43d0ae1584a0711
sru-robot-deployment	https://github.com/leggedrobotics/sru-robot-deployment	568a96c6c704d9dede4d7293fa09b98d9cbff4e0
tita_rl	https://github.com/DDTRobot/tita_rl	77abbc367a2db3a2036a53e38930e80620e9f915
titatit_rl	https://github.com/DDTRobot/titatit_rl	6d7aa4b0cbd1395961a7c484f6329ec9b4000cbd
tron1-mujoco-sim	https://github.com/limxdynamics/tron1-mujoco-sim	988123a60bd27a32332529a916266b258c38f6ea
tron1-rl-deploy-python	https://github.com/limxdynamics/tron1-rl-deploy-python	56b23cb442c0a09908e17c8408c8e9c735359eab
tron1-rl-isaacgym	https://github.com/limxdynamics/tron1-rl-isaacgym	86f45da6b430330d9fc003a0bd150f7d26f00267
tron1-rl-isaaclab	https://github.com/limxdynamics/tron1-rl-isaaclab	a5645b1b4798c38a6076103ee6261b06865578e2
tron2_rl_deploy_python	https://github.com/limxdynamics/tron2_rl_deploy_python	74241390bcd2626638216a7f9e2132de672c2608
tron2_rl_lab	https://github.com/limxdynamics/tron2_rl_lab	3ce61328d2e108fe3a6de361cd6b3c5b8638cabd
TRON2_YG_LAB	https://github.com/limxdynamics/TRON2_YG_LAB	6ff402bb5d02ae18633b0793842506cd8e6f1698
troncamp-web-locomotion	https://github.com/limxdynamics/troncamp-web-locomotion	537652fb06017641c5e149ec6af36d951f0953ee
unitree_rl_gym	https://github.com/unitreerobotics/unitree_rl_gym	276801e46c5d433564f24658bac64f254b7d2d4b
unitree_rl_lab	https://github.com/unitreerobotics/unitree_rl_lab	4960b84732b0c2ec593dccbfe963fda1bcd7b1e3
unitree_rl_mjlab	https://github.com/unitreerobotics/unitree_rl_mjlab	1425b15f73bd4095f0df53709d7c389c3eb9e790
walk-these-ways	https://github.com/Improbable-AI/walk-these-ways	0e7236bdc81ce855cbe3d70345a7899452bdeb1c
Wheel-Legged-Gym	https://github.com/clearlab-sustech/Wheel-Legged-Gym	c354431e5633eb98d9663fa3fbe444201d2de383
wheel_quadruped_genesis	https://github.com/EmberLuo/wheel_quadruped_genesis	79a5ea6481321ab9de3c01ad21feb763d97a4953
wheellegged_control	https://github.com/yiqiuqwq/wheellegged_control	6b00e3fcc4e706874116644eb0de7932eba7912b
EOF
echo done
