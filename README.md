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
.venv/bin/mjpython scripts/view_scene.py --find-can   # the robot works out the state live from its own sensors
.venv/bin/python scripts/reconstruct_clips.py    # hand and can in 3D from three videos, graded against the labels
.venv/bin/python scripts/find_picked_objects.py  # outline whatever people pick up: no names, no labels
.venv/bin/python scripts/follow_picked_objects.py # wrap each one in a box and follow it through the lift
.venv/bin/python scripts/copy_picked_objects.py   # count which of those pickups the robot can copy
.venv/bin/python scripts/prepare_scans.py         # get the 3D scans of the real objects
.venv/bin/python scripts/train_any_object.py      # train on those, and test on objects it has never seen
.venv/bin/python scripts/evaluate_pickups.py trained  # pickup rate on random objects it learned from
.venv/bin/python scripts/evaluate_pickups.py any      # the same with any object, most of them never seen
.venv/bin/mjpython scripts/try_can.py             # move the can yourself, press Enter, and watch the policy try
.venv/bin/mjpython scripts/try_any_object.py      # the same with 13 objects; run train_any_object.py --all --seeds 3 first
.venv/bin/mjpython scripts/try_any_object.py --box # the older policy; run train_any_object.py --box --all first
.venv/bin/python scripts/train_can_policy.py     # learn the soup can from human clips and test it in new places
.venv/bin/python scripts/train_state_policy.py   # train and test the state → action policy on the ball
.venv/bin/python scripts/replay_human.py      # copy human soup can pickups (needs DexYCB in data/dexycb)
.venv/bin/mjpython scripts/replay_human.py --watch   # watch them live
.venv/bin/python scripts/score_hand_tracking.py   # track the hand from one camera and grade it
.venv/bin/python -m pytest                      # run the checks
```

The scene is defined in `src/hdr/sim/scene.py`. The full plan is in [PLAN.md](PLAN.md).
