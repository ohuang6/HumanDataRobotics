# HumanDataRobotics

This project is a learning project for myself. We are going to build a pipeline for robots to learn how to perform basic human actions such as picking up different objects from standard single frame of reference human video data. 

The idea is that we want to see if we can allow robots to learn from the most basic and abundant data.

## Getting started

```bash
./scripts/setup.sh                              # install everything (needs Python 3.13)
.venv/bin/mjpython scripts/view_scene.py        # open the interactive scene (macOS)
.venv/bin/mjpython scripts/view_scene.py --click    # double-click a point, the gripper goes there
.venv/bin/mjpython scripts/view_scene.py --click --forces   # same, with force graphs
.venv/bin/mjpython scripts/view_scene.py --pickup   # watch the scripted expert pick up the ball
.venv/bin/mjpython scripts/view_scene.py --frames   # same, with coordinate frames drawn
.venv/bin/python scripts/show_transforms.py     # print every frame's matrix
.venv/bin/python scripts/render_cameras.py      # save both camera views to outputs/
.venv/bin/python scripts/record_demos.py --count 200   # record pickups to data/ball_pickups/
.venv/bin/python scripts/show_demo.py data/ball_pickups/demo_0000.npz   # look inside one
.venv/bin/python scripts/label_demos.py   # turn the demos into training labels
.venv/bin/python scripts/train_policy.py      # train the wrist-camera policy
.venv/bin/python scripts/evaluate_policy.py   # count its pickups from 100 new places
.venv/bin/mjpython scripts/view_scene.py --policy   # place the ball yourself, press Enter, watch it try
.venv/bin/python scripts/replay_human.py      # copy human soup can pickups (needs DexYCB in data/dexycb)
.venv/bin/mjpython scripts/replay_human.py --watch   # watch them live
.venv/bin/python -m pytest                      # run the checks
```

The scene is defined in `src/hdr/sim/scene.py`. The full plan is in [PLAN.md](PLAN.md).
