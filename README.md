# HumanDataRobotics

**A simulated robot arm that learned to pick things up in two ways: by watching people, and by trying it itself.**

| | [Imitation learning](#imitation-learning-watching-people) | [Reinforcement learning](#reinforcement-learning-trying-it-itself) |
|---|---|---|
| Learns from | 45 human pickups, 84 seconds of video | 500,000 steps of its own practice, no examples |
| Algorithm | Copy what the hand did next | Soft actor-critic (SAC), written from scratch |
| Objects it trained with | **86%** (259 of 300) | **94%** (94 of 100) |
| Objects it had **never seen** | **75%** (155 of 208) | **96%** (96 of 100) |

In both, the robot finds the object with its own depth cameras when it is scored, and a pickup counts if it holds the object 10 cm up for a second. **The two columns are not a race:** they were tested on different objects, places and starting poses.

## Imitation learning: watching people

![Six pickups: a mustard bottle, a banana and a soup can from the training videos, and an apple, a Rubik's cube and a screwdriver the robot had never seen](docs/pickups.gif)

*Six successful tries from the test below, at real speed. The robot was never shown a robot doing it.*

The scores are those of the best of three training runs; [the others did worse](#what-it-cannot-do-yet).

### How it works

```mermaid
flowchart LR
    subgraph Training
        A[Video of a person<br>picking something up] --> B[Hand and object<br>in 3D, over time]
        B --> C[The same motion<br>for a two-finger gripper]
        C --> D[Policy]
    end
    subgraph Robot
        E[Two depth cameras] --> F[Object as 3D points,<br>seen from the gripper]
        F --> D
        D --> G[Move, turn,<br>grip or not]
        G -->|every 0.2 s| E
    end
```

1. **Watch.** Track the hand, notice when it grabs something, and outline whatever was between the fingers. No object names and no human labels are used.
2. **Translate.** The thumb becomes one finger of the gripper, the index and middle fingers the other. A clip is kept only if the robot can lift the object by copying it.
3. **Learn.** A small [PointNet](https://arxiv.org/abs/1612.00593) (176,000 weights) learns what the hand did next, given the object's points as seen from the gripper. It also learns when to grip. It trains in a few minutes on a laptop.
4. **Act.** Five times a second the robot looks again, finds the object and picks its next small move. If it bumps the object, it sees where it went.

### What the robot sees

![The scene, the depth pictures of both cameras, and the 3D points of the object that the policy gets](docs/what_it_sees.png)

The robot knows its own shape and joint angles, so it knows what its cameras would see if the table were empty. Anything closer than that is the object. The simulator never tells it where the object is.

### What made it better

Every row was measured on the same tries as the one before it, within each test.

| Change | Picked up |
|---|---|
| **First test:** 495 pickups, objects lying on any side | |
| A box around the object, and how wide to open the jaws | 44% |
| The object's 3D points instead of a box | 45% |
| Decide *grip or not* instead of a jaw width | 55% |
| Add a fixed depth camera to the one on the wrist | 64% |
| **Current test:** 300 pickups of any object, lying like in the videos | |
| Look once, then move | 60% |
| Look again before every move, at the person's real speed | **78%** |

The first test averages three training runs, the current one uses the best of them. Over all three runs, looking again took the score from 59% to 66%.

**The test:** a random object at a random place, turned at random. It counts if the robot holds it 10 cm up for a second. There are 39 kinds of objects, 26 of which are in none of the videos. With 300 tries, luck alone can move a result by about 5 points.

## Reinforcement learning: trying it itself

![Six pickups by the reinforcement learning policy: an orange, a meat can and a wrench it practiced with, and a banana, a hammer and a mustard bottle it never practiced with](docs/pickups_rl.gif)

*Six successful tries, at real speed, seen only with its own cameras.*

Here nobody shows the robot anything. It tries, gets a reward for progress, and slowly finds out what works.

```mermaid
flowchart LR
    A[Object as 3D points<br>+ 6 gripper numbers] --> B[PointNet]
    B --> C[Actor:<br>what to do]
    C -->|move, turn, grip<br>every 0.2 s| D[Simulator]
    D --> A
    D -->|reward| E[Replay buffer]
    E --> F[Two critics:<br>how good was it?]
    F -->|improve| C
```

- **What it sees:** 128 points on the object as seen from the gripper, plus the gripper's tilt, height and opening, and whether it holds something.
- **What it does:** moves up to 5 cm along each axis, turns, and opens or closes, five times a second.
- **What it is rewarded for:** getting closer (2 per metre), gripping (1), lifting while holding (up to 2), and holding it up (2). Undoing progress costs what it earned. Moving, turning and switching the grip cost a little.
- **What it practices with:** made-up boxes, balls and cylinders of random size, and 3D scans of real objects. Ten more scans are kept only for testing. Every try starts with another object, place, side and arm pose.
- **The algorithm:** SAC with two critics, target networks, a replay buffer and a self-tuning exploration bonus, in PyTorch, without a reinforcement learning library.

To be fast, practice uses points worked out from the object's exact place in the simulator, keeping only those the cameras could see. The scores below use the camera pictures.

| 100 tries each | Fingers fit around it | Too wide from above |
|---|---|---|
| Scans it practiced with | **77 of 80** | 17 of 20 |
| Scans it had never seen | **86 of 86** | 10 of 14 |
| Made-up flat boxes | | 54 of 100 |

**Do not trust the "too wide" column yet.** Surfaces in the simulator give way a little when pushed hard, and the robot learned to use that to tip up flat boxes. In an earlier test it lifted 70 of 150, but only 6 of 150 once the surfaces were made hard. Objects that fit kept working: 45 of 51 that it practiced with, and 51 of 52 that it had not.

## What it cannot do yet

- **Both have only ever run in simulation**, with one object on the table.

Imitation learning:

- **The videos are not ordinary ones yet.** They come from a dataset filmed with several calibrated depth cameras, and three of them are used. Learning from a single normal camera is the goal.
- **Training depends on luck.** The same recipe run three times picked up 77, 69 and 51 of the same 100 random objects. With so few videos, small differences matter a lot.
- It often **bumps the object** before gripping it.
- Some shapes still defeat it: a wrench (0 of 5), an extra large clamp (1 of 6), a spoon (2 of 8), and anything wider than its 8 cm jaws.
- Before the policy takes over, a planned move brings the gripper to where a person's hand would start.

Reinforcement learning:

- **Flat boxes** wider than the gripper: what it learned relies on soft surfaces, as described above.
- **It needs a simulator** to practice in, for 500,000 steps. The human videos are 84 seconds.

## Try it

Needs macOS and Python 3.13.

```bash
./scripts/setup.sh                                        # install everything
.venv/bin/mjpython scripts/view_scene.py --click          # double-click a point, the gripper goes there
```

### Imitation learning

This needs [DexYCB](https://dex-ycb.github.io) in `data/dexycb` (12 GB per person filmed). Trained policies are not included.

```bash
.venv/bin/python scripts/find_picked_objects.py           # 1. outline whatever people pick up
.venv/bin/python scripts/follow_picked_objects.py         #    and follow it through the lift
.venv/bin/python scripts/copy_picked_objects.py           # 2. count which pickups the robot can copy
.venv/bin/python scripts/prepare_scans.py                 #    get 3D scans of real objects to test with
.venv/bin/python scripts/train_any_object.py --all --seeds 3   # 3. train
.venv/bin/python scripts/evaluate_pickups.py any          # 4. measure the pickup rate (or: trained)
.venv/bin/mjpython scripts/try_any_object.py              #    or put objects down yourself and watch
```

### Reinforcement learning

This needs the 3D scans from `prepare_scans.py` above. It saves the policy in `outputs/rl/pickup.pt`.

```bash
.venv/bin/python scripts/rl/train.py                      # 1. practice
.venv/bin/python scripts/rl/evaluate.py                   # 2. measure the pickup rate, with cameras only
.venv/bin/mjpython scripts/rl/watch.py                    #    or put objects down yourself and watch
```

<details>
<summary>All the other scripts</summary>

```bash
.venv/bin/mjpython scripts/view_scene.py                  # open the interactive scene
.venv/bin/mjpython scripts/view_scene.py --click --forces # with force graphs
.venv/bin/mjpython scripts/view_scene.py --pickup         # watch the scripted expert pick up a ball
.venv/bin/mjpython scripts/view_scene.py --frames         # same, with coordinate frames drawn
.venv/bin/mjpython scripts/view_scene.py --policy         # place the ball yourself, press Enter, watch it try
.venv/bin/mjpython scripts/view_scene.py --find-can       # the robot works out the state live from its own sensors
.venv/bin/python scripts/show_transforms.py               # print every frame's matrix
.venv/bin/python scripts/render_cameras.py                # save both camera views to outputs/

# The first version: a ball, learned from scripted robot demos
.venv/bin/python scripts/record_demos.py --count 200      # record pickups to data/ball_pickups/
.venv/bin/python scripts/show_demo.py data/ball_pickups/demo_0000.npz   # look inside one
.venv/bin/python scripts/label_demos.py                   # turn the demos into training labels
.venv/bin/python scripts/train_policy.py                  # train the wrist-camera policy
.venv/bin/python scripts/evaluate_policy.py               # count its pickups from 100 new places
.venv/bin/python scripts/train_state_policy.py            # train and test the state → action policy

# The second version: one soup can, learned from people
.venv/bin/python scripts/reconstruct_clips.py             # hand and can in 3D from three videos, graded against the labels
.venv/bin/python scripts/replay_human.py                  # copy human soup can pickups (mjpython and --watch to see them)
.venv/bin/python scripts/train_can_policy.py              # learn the soup can and test it in new places
.venv/bin/mjpython scripts/try_can.py                     # move the can yourself, press Enter, and watch
.venv/bin/python scripts/score_hand_tracking.py           # track the hand from one camera and grade it

# The policy before this one, which sees a box around the object
.venv/bin/python scripts/train_any_object.py --box --all
.venv/bin/mjpython scripts/try_any_object.py --box

.venv/bin/python -m pytest                                # run the checks
```

</details>

## Where things are

| Folder | What it does |
|---|---|
| `src/hdr/vision` | Find hands and objects, in the videos and live on the robot |
| `src/hdr/retarget` | Turn a hand's motion into a gripper's |
| `src/hdr/learn` | Imitation learning: the policies, their training, and driving the robot with them |
| `src/hdr/rl` | Reinforcement learning: the practice environment, the networks and SAC |
| `src/hdr/kinematics`, `src/hdr/motion` | Forward and inverse kinematics, and smooth paths, written from scratch |
| `src/hdr/sim` | The [MuJoCo](https://mujoco.org) scene, sensors and scanned objects |

This is a personal learning project. The original plan, with the research behind it, is in [PLAN.md](PLAN.md); some of it has changed since.

## Built on

[DexYCB](https://dex-ycb.github.io) (videos, CC BY-NC 4.0) · [YCB objects](https://www.ycbbenchmarks.com) (3D scans) · [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Franka Panda model) · [MediaPipe](https://ai.google.dev/edge/mediapipe) (hand tracking) · [SAM 2](https://github.com/facebookresearch/sam2) (outlines)
