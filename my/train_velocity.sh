#!/bin/bash
# 歩行ポリシーの学習（2026-12-05〜06、RTX 5060 Ti、約8時間）
cd "$(dirname "$0")/../microduck_rl"
uv run --no-sync train Mjlab-Velocity-Flat-MicroDuck \
  --env.scene.num-envs 4096 \
  --agent.logger tensorboard \
  --agent.experiment-name velocity_pai2 \
  --agent.max-iterations 15000
