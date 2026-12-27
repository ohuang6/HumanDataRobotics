# HumanDataRobotics: Methodology and Plan

**Status:** draft 2, revised for a gripper arm · **Last updated:** 2026-12-23

**Goal:** give the system single-camera videos of people picking up objects, and get back a simulated robot arm with a two-finger gripper that can pick up those objects, and ideally similar ones it has never seen.

How to read the evidence in this document:

- Linked facts come from the linked source, checked on the date above.
- **[measured]** means I ran it on your Mac.
- **[judgment]** means it is my recommendation, not an established fact.
- **[verify]** means check it before relying on it.

---

## 1. The plan in one page

1. **Reconstruct.** Turn each video into a 3D record: hand pose, object shape and object pose for every frame, in metres, with gravity pointing down.
2. **Translate.** Turn a five-finger human grasp into a two-finger gripper grasp on the same part of the object, then follow the human's path. This is the central problem of the project: the two "hands" are very different, so the motion cannot simply be copied.
3. **Fix it with physics.** For each clip, train a reinforcement learning (RL) policy that makes small corrections to the translated motion until the object lifts reliably in simulation.
4. **Generalize.** Distill those per-clip experts into one policy that sees only the robot and the object, never the human motion. This is the policy that has "learned to pick things up".

**The most important choice is the order we build in.** We do not start with video. We start with a dataset that already has correct 3D hand and object poses, get steps 2–4 working on that, and only then replace the correct poses with our own video estimates, one component at a time. If we started from raw video and the robot dropped the object, we could not tell whether vision, translation or RL was at fault.

| Decision | Recommendation | Main reason |
|---|---|---|
| Robot | Franka Panda arm with its parallel-jaw gripper | **Decided:** gripper arm, the conventional setup. Panda is my pick of model (§6.2) |
| Simulator | MuJoCo | Runs properly on your Mac; the same models move to GPU later |
| First dataset | DexYCB | 1,000 short grasping clips with ground truth |
| Second dataset | HO-Cap | Honest test of the vision stage (see §4.2) |
| Hand/object separation | SAM 3.1, with SAM 2 as fallback | Text-prompted video masks |
| Hand pose | WiLoR | Strong single-frame model, suits a fixed camera |
| Object shape | Known scan first, then SAM 3D Objects | Adds one source of error at a time |
| Object pose | FoundationPose with estimated depth | Standard choice; needs a depth workaround for RGB video |
| Learning | Residual PPO experts, then one distilled policy | Adapts a recipe several recent papers share |
| Compute | Mac for simulation and RL; rented 48 GB GPU for vision | See §3 |

---

## 2. What has been done already

This is an active field, which is good for us: the recipe is known to work and there is code to compare against.

| Work | What it shows | How we use it |
|---|---|---|
| [HumanEgo](https://arxiv.org/abs/2605.24934) (2026) | Treats the thumb and index finger as a virtual two-finger gripper; policies run on a real robot with no robot training data. Uses smart glasses, not ordinary video | Starting point for our hand-to-gripper step |
| [VideoManip](https://arxiv.org/abs/2602.09013) (Feb 2026) | RGB video → dexterous policies. 70.25% simulated grasp success over 20 objects | Multi-finger hands, but our vision stage follows its structure |
| [C2Dex](https://arxiv.org/abs/2608.07045) (Aug 2026) | Monocular video → robot motion on DexYCB. 57.78% end-to-end success; strongest baseline 17.78% | Source of the "stable contact" idea, and a rough sense of achievable yield |
| [REGRIND](https://arxiv.org/abs/2607.11874) (Jul 2026, [MIT code](https://github.com/yunhaif/regrind)) | Simple recipe: retarget, then residual RL tracking object keypoints | Template for our RL stage |
| [SPIDER](https://github.com/facebookresearch/spider) (Meta) | Physics-based retargeting, plus a [released set](https://huggingface.co/datasets/retarget/retarget_full) with 1,111 successful DexYCB trajectories across four robot hands | Source of simulation-ready DexYCB meshes. Its hands are multi-fingered, so results are not directly comparable |
| [NVIDIA Video to Data](https://github.com/nvidia-isaac/video_to_data) | Full video-to-policy pipeline, verified on one 48 GB GPU | Source of packaged vision models; fallback if ours stalls |
| [Retargeting the Object, Not the Hand](https://arxiv.org/abs/2610.20351) (Oct 2026) | 31.2% of 157 robot/clip pairs pass a kinematic check in simulation | Supports treating object motion as the target |

Most of the closest video-to-robot work uses multi-finger hands. Their numbers are context for us, not targets we can compare with directly.

**Three lessons:**

- **Copying the hand is not enough.** Nearly all of these add a physics or RL correction step.
- **Object motion is the goal; hand motion is a hint.** Rewards should mostly be about the object.
- **Expect to lose clips.** The best end-to-end DexYCB result from monocular video that I found is under 60%. We need automatic quality filters, and we should report how many clips survive each stage.

**What is ours, then?** This is a learning project, so it does not need to be novel. But two questions are worth answering carefully, and the plan is built around them: *how much does the human video actually help a gripper, compared with methods that never see it?* and *which vision error hurts the robot most?*

---

## 3. Hardware: what runs where

Your machine is an M2 Pro (8 performance + 4 efficiency cores) with 16 GB RAM, about **34 GB of free disk**, and no NVIDIA GPU.

### Simulation runs well on the Mac

I timed MuJoCo 4.2.0 with the full Panda arm **gripping and holding a soup-can-sized object**, at a 5 ms timestep **[measured]**:

| Threads | Physics steps/s |
|---:|---:|
| 1 | ~27,000 |
| 8 | ~224,000 |
| 12 | ~252,000 |

At 20 control decisions per second there are 10 physics steps per decision, so about 25,000 decisions/s. That is roughly **33 minutes of pure physics for a 50-million-step training run**. Policy updates and reward code add to that, and I have not measured them. Per-clip RL on the Mac looks practical; Phase 2 confirms it.

### Vision mostly does not

- [SAM 3](https://github.com/facebookresearch/sam3) lists a CUDA GPU as a prerequisite.
- [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects/blob/main/doc/setup.md) needs Linux and at least 32 GB of GPU memory.
- [MoGe](https://github.com/microsoft/MoGe) states that macOS is not supported.
- FoundationPose is distributed as a CUDA setup.

**Recommendation:** rent a 48 GB card (RTX A6000 or L40S) only for vision batches. RunPod [lists](https://www.runpod.io/pricing) about $0.69/hr for an A6000 and $0.82/hr for an L40S; marketplace prices can be lower. Forty hours would cost about $28–33 at those rates, plus storage. Vision results are saved to disk, so each clip is processed once.

> **Rental trap:** NVIDIA's modules run as Docker containers, and RunPod GPU pods [cannot run Docker inside them](https://docs.runpod.io/tutorials/pods/build-docker-images). Rent a full virtual machine, such as a Vast.ai VM instance, or install the models without Docker.

### Disk is the immediate constraint

DexYCB is [119 GB, or 12 GB per subject](https://dex-ycb.github.io). Datasets therefore go on your external SSD, which has 1.2 TB free. Code and the simulator stay on the Mac and run without it.

---

## 4. Data

### 4.1 A ladder from easy to realistic

| Level | Source | Hand and object poses | Object shape | Purpose |
|---|---|---|---|---|
| **L0** | DexYCB labels | Ground truth | Scanned | Build retargeting and RL |
| **L1** | DexYCB / HO-Cap, one camera | Estimated | Scanned | Measure pose error |
| **L2** | Same videos | Estimated | Estimated | Measure shape error |
| **L3** | Your phone videos | Estimated | Estimated | The real goal, controlled filming |
| **L4** | Internet clips | Estimated | Estimated | Stretch goal |

From L1 up, **the pipeline sees one RGB camera only.** Depth and the other views are used solely for grading.

### 4.2 Datasets

| Dataset | Contents | Size | License | Role |
|---|---|---|---|---|
| [DexYCB](https://dex-ycb.github.io) | 1,000 grasps, 10 people, 20 objects, 8 fixed cameras | 119 GB | CC BY-NC 4.0 | Main training data |
| [HO-Cap](https://irvlutd.github.io/HOCap/) | 64 objects, 9 people, longer tasks | Poses 24 MB, meshes 53 MB; subjects 3–21 GB each | CC BY 4.0 | Vision test set |
| [HOT3D](https://arxiv.org/abs/2411.19167) | 33 objects, headset cameras | Large **[verify]** | **[verify]** | Later, moving camera |
| [HOI4D](https://arxiv.org/abs/2406.06843) (described in the HO-Cap paper) | 4,000+ first-person clips, 800 objects | Large **[verify]** | **[verify]** | Later, object variety |

> **Evaluation trap:** [HaMeR](https://arxiv.org/abs/2312.05251) and [WiLoR](https://arxiv.org/abs/2409.12259) both list DexYCB in their training data. Hand-pose accuracy measured on DexYCB would look better than it really is. Neither paper lists HO-Cap, so **vision numbers are reported on HO-Cap** and on our own videos.

**A gripper helps here:** it has no left or right, so we can use clips of either hand.

DexYCB clips do not all include a full lift. SPIDER handled this by [appending a synthetic lift](https://github.com/facebookresearch/spider/blob/main/docs/usage/lifted-datasets.md) when needed. We do the same, and label those clips.

### 4.3 Which objects a gripper can hold, and splits

The Panda gripper opens to 80 mm. I measured the narrowest side of all 20 DexYCB objects from their meshes **[measured]**:

| Group | Objects (narrowest side) |
|---|---|
| **Good fit** | sugar box (45 mm), foam brick (51), potted meat can (57), mustard bottle (58), soup can (67), bleach cleanser (68), banana (36) |
| **Depends how it is lying** | gelatin box (30), pudding box (38), tuna can (34), cracker box (72, very tight) |
| **Only by a handle, rim or grip** | mug (body 81), pitcher (132), bowl (rim), power drill |
| **Thin; fingertips may hit the table** | large marker (19), scissors (15), extra-large clamp |
| **Too wide: excluded** | master chef can (102), wood block (89) |

The narrow side must also be *reachable*. A tuna can is 34 mm tall but 85 mm across, so lying flat it cannot be gripped from above.

- **Start with three:** soup can, sugar box, mustard bottle.
- **Then expand** to as many as 14 training objects.
- **Hold out four entirely:** potted meat can and bleach cleanser (similar to training objects), mug and large marker (harder).
- Also hold out **two people**, so we test new grasping styles.
- Fix the splits in a committed file before any training.

### 4.4 Filming our own videos (L3)

- Phone on a tripod, fixed exposure and focus, 60 fps if possible to reduce motion blur.
- Three-quarter view from slightly above. One hand, one rigid object, plain table.
- **Show the object alone for a second before the hand enters.** That clear view is what we build the 3D shape from.
- **Put a bank card or printed marker of known size on the table.** One camera cannot tell a small near object from a large far one, and a known size fixes that cheaply.
- Lift at least 15 cm and hold for one second.
- Choose objects **less than about 7 cm across** somewhere reachable, or with a handle.
- Grasp naturally. Do not imitate a gripper, because handling ordinary human grasps is the point.
- Avoid transparent, shiny, soft or very thin objects at first.
- Get consent from anyone filmed, and keep faces out of frame.

---

## 5. Pipeline

```mermaid
flowchart LR
    V[RGB video] --> S[Separate hand<br/>and object]
    S --> H[Hand pose]
    S --> O[Object shape<br/>and pose]
    V --> D[Depth, camera,<br/>gravity]
    D --> H
    D --> O
    H --> J[Joint cleanup]
    O --> J
    J --> Q{Quality<br/>gate}
    Q --> R[Translate to<br/>gripper grasp]
    GT[Ground-truth<br/>labels] -.L0 shortcut.-> R
    R --> E[Per-clip RL<br/>expert]
    E --> P[One general<br/>policy]
```

Every stage reads and writes files, so any stage can be rerun, inspected, or replaced with ground truth.

### 5.1 Separating the hand from the object

1. Prompt **SAM 3.1** with text ("hand", "red soup can") to get a mask of each through the whole video. If text fails, click on the object in the first frame.
2. Keep hand and object as **separate tracks**. Where the hand covers the object, those pixels are *unknown*, not "no object". Later stages must ignore them rather than treat them as evidence.
3. Record how much of the object is visible in each frame. This becomes a confidence score.
4. Build the object's 3D shape from a **frame before contact**, when nothing covers it. This avoids most of the separation problem.

**Fallback:** SAM 2 with a click prompt. It is Apache-2.0 licensed, and it is what NVIDIA's pipeline uses with Grounding DINO.

### 5.2 Depth, camera and gravity

- **MoGe-2 or MoGe-3** estimates depth in metres and the camera's field of view. Use known camera intrinsics when available.
- **GeoCalib** estimates which way is down. Cross-check it by fitting a plane to the table.
- Hand and object must use the **same depth estimate**. Otherwise they float apart even when each looks right on its own.

### 5.3 Hand pose

- **WiLoR** produces a MANO hand (a standard parametric 3D hand model) for each frame.
- Fix one hand shape per person, then smooth over time.
- Correct the hand's distance from the camera using the shared depth map, as VideoManip does.
- **Alternatives:** HaMeR, whose code is MIT licensed, or HaWoR if the camera moves.

### 5.4 Object shape and pose

**Shape**

- L0–L1: use the dataset's scanned mesh.
- L2 and up: **SAM 3D Objects** from the pre-contact frame. If 32 GB of GPU memory is a problem, [Hunyuan3D 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) lists 10 GB for shape alone.
- Generated meshes have unreliable size. Set the scale from the reference card, or by testing several sizes and keeping the one whose outline best matches the mask.

**Pose**

- **FoundationPose** tracks position and rotation. It expects a depth sensor, so we feed it estimated depth.
- **Alternative:** [RGBTrack](https://arxiv.org/abs/2506.17119), designed to run FoundationPose without depth.
- **Symmetric objects:** a plain can looks the same as it spins, so score it with a symmetry-aware metric.

### 5.5 Joint cleanup

Separate estimates will not agree. The hand may pass through the can or hover beside it. Optimize the whole clip together using facts about picking things up:

- **Before contact**, the object rests still on the table.
- **After the grasp**, the object moves with the hand, so contact points on the object should stay nearly constant. This is C2Dex's central idea, and it also carries us through frames where the object is hidden.
- The hand should not pass through the object, and motion should be smooth.
- The result must still match the masks and 2D hand keypoints.

### 5.6 Quality gate

Each clip gets automatic checks and a pass, or a named failure reason:

- the rendered object matches its mask
- the object does not move before contact
- hand-object overlap is small
- there are no sudden jumps in position or depth
- the object rises during the lift

Set thresholds using L1 data, where we know the truth. **Publish the full funnel** (videos in → reconstructed → passed → lifted in simulation), not just the final success rate.

### 5.7 File format

One file per clip, identical whether the poses came from labels or from video:

| Field | Shape | Notes |
|---|---|---|
| `mano_pose`, `mano_shape`, `wrist_pose` | per frame / per clip | metres |
| `hand_joints` | T × 21 × 3 | metres |
| `object_pose` | T × 7 | position + quaternion |
| `object_mesh`, `mesh_scale` | path, number | |
| `contact`, `confidence` | per frame | |
| `fps`, `source_level`, `provenance` | per clip | L0–L4, model versions |

**Conventions:** z up, metres, origin on the table, quaternions as `wxyz` to match MuJoCo. Convert once, on load, with unit tests. Mixed-up coordinate frames are a likely source of silent bugs.

---

## 6. Simulator and robot

### 6.1 Simulator

| | Mac | GPU scaling | Assessment |
|---|---|---|---|
| **MuJoCo** | Yes, fast **[measured]** | MuJoCo Warp / [mjlab](https://github.com/mujocolab/mjlab) | **Recommended** |
| ManiSkill 3 | [CPU only on macOS](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/macos_install.html) | Yes, CUDA | Good ready-made tasks; better if we go visual |
| Isaac Lab | Needs an NVIDIA GPU for our use | Yes | Used by REGRIND and NVIDIA's pipeline; every session would be rented |

We write our environment directly on MuJoCo's multi-threaded CPU stepping. mjlab is the scale-up route: it needs an NVIDIA GPU to train and supports macOS for evaluation only.

### 6.2 Robot

**Decided: a robot arm with a two-finger gripper.** It is the conventional setup, and results carry over to common hardware more easily.

**Recommended model: Franka Panda with its standard gripper [judgment].**

- A combined arm-and-gripper model is ready in MuJoCo Menagerie (Apache-2.0).
- It is very common in robot-learning research, so examples and comparisons are easy to find.
- **Alternative:** UR5e with a Robotiq 2F-85, which has a more industrial feel and opens to 85 mm. Menagerie has both parts, but we would have to join them.

The policy commands the **gripper's position, rotation and opening**, not individual joints. A controller works out the joint angles. That keeps the policy mostly independent of the arm, so switching later is manageable.

**What the choice changes**

| Easier | Harder |
|---|---|
| 7 action values instead of 20+ | Human grasps do not map directly to two fingers |
| Simpler contacts and faster training | Object width is a hard limit |
| Clips of either hand are usable | Only two contact areas, so objects can twist or slip |
| The arm is included from day one | The arm must reach every pose without hitting the table |

### 6.3 Physics setup

- Split object meshes into convex pieces with **CoACD**. MuJoCo treats a mesh as its convex hull, which would fill in a mug's handle and opening.
- Use published YCB weights for known objects, and a plausible range for unknown ones.
- **Raise the gripper's force.** Menagerie's default Panda gripper behaves like a weak spring. In my test it squeezed a 61 mm, 350 g can with only 3 N and dropped it. At 45 N it lifted the can 15 cm and held it **[measured]**. Set this from the real gripper's specification, or RL will appear to fail for no reason.
- Check stability first: an object resting on the table must not drift, and a firm scripted grasp must hold.

---

## 7. Learning

### 7.1 Translating a human grasp into a gripper grasp

People often wrap their whole hand around an object. Copying the thumb and index finger alone would often put the gripper in the wrong place. So we transfer **where and how** the person grasped, not the finger positions.

1. **Read the human's intent** from the clip: which part of the object was touched, the direction of approach, when the grasp closed, and how the object moved afterwards.
2. **List possible gripper grasps** on the object's mesh: pairs of opposing surfaces less than about 75 mm apart.
3. **Remove impossible ones:** the gripper hits the table or object, or the arm cannot reach.
4. **Score the rest** by closeness to the human's contact area, similarity of approach direction, and stability. Keep the best few, not just one.
5. **Build the motion.** Before contact, follow the human's approach. After the grasp, keep the gripper fixed relative to the object and follow the **object's** path. Open and close at the human's contact times.
6. **Solve for arm joints** with [mink](https://github.com/kevinzakka/mink), respecting joint limits and collisions.

If nothing survives step 3, record "not graspable with this gripper" and move on. That is a useful result, not a bug.

**Simple baseline:** treat thumb and index finger as the two jaws, as HumanEgo does. It takes the gripper's position from the midpoint of the fingertips but its rotation from the **knuckles**, because the direction between fingertips becomes unreliable once they close together.

### 7.2 Stage A: per-clip experts

- **Algorithm:** PPO.
- **Action:** a small correction to the translated gripper pose, plus the gripper opening. With zero correction it replays the translated motion, so learning starts somewhere sensible.
- **Observations:** arm joints and velocities, gripper opening, object pose and velocity, jaw-to-object vectors, contacts, and upcoming reference frames.
- **Reward:**

| Term | Weight | Purpose |
|---|---|---|
| Object follows its reference path | High | The actual task |
| Both jaws in contact while the human was holding | Medium | Encourages a real grasp |
| Gripper near the translated path | Low | Keeps the human's approach and grasp choice |
| Effort and jerkiness | Small penalty | Smooth motion |

- **RL only where needed:** two-finger grasps are simple enough that some clips may work by replay alone. If replay already survives the variations below, use it as the expert and skip RL.
- **Training aids:** start episodes at random points along the clip, end them early when the object is lost, and begin with loose tracking tolerances that tighten.
- **Variation:** move and rotate the object *and* its reference path together on the table. Everything is stored relative to the object, so one video yields many starting positions. Also vary mass, friction and object size.

### 7.3 Stage B: one general policy

Stage A policies follow a script, because they are given the motion from the video. That is not yet "learning to pick things up".

- **Input:** robot state, object pose, and a set of points on the object's surface so the policy can see its shape. **No human motion and no clip timer.**
- **Training:** collect successful expert rollouts and imitate them. Then use DAgger: let the new policy act, ask the experts what they would have done, and retrain.
- **Model:** begin with a small network that predicts short action sequences. Move to [Diffusion Policy](https://arxiv.org/abs/2303.04137) or [3D Diffusion Policy](https://arxiv.org/abs/2403.03954) if it averages conflicting grasps into a bad one.

### 7.4 Stage C (optional): policy from camera images

Replace the exact object pose with simulated camera input. This needs a rented GPU and is not required for the main goal.

### 7.5 Why not something else?

- **End-to-end video → action:** ordinary video has no robot actions to learn from.
- **Fine-tuning a large vision-language-action model:** costly, and it hides the parts you want to learn. It could consume our generated demonstrations later.
- **Methods without human data:** kept as baselines, because they are the only way to show the videos help.
- **A dexterous hand:** ruled out in favor of the conventional gripper. It would shrink the gap between human and robot hands, but make control much harder.

---

## 8. Evaluation

### 8.1 Success

A pickup succeeds if the object **rises at least 10 cm and stays held for 1 second**. For clips that follow a demonstration, we also report how far the object ends up from where the human took it.

Use at least 100 randomized trials per object and 3 training seeds. Report per-object results with confidence intervals, not only the average.

### 8.2 Vision metrics

- **Hand:** average joint error in mm, before and after alignment
- **Object:** ADD-S, a symmetry-aware pose error
- **Shape:** surface distance and size error
- **Together:** overlap depth, and contact-timing error

### 8.3 Experiments that matter

| # | Question | Comparison |
|---|---|---|
| E1 | Does human video help? | Ours vs (a) RL with no human data, same training budget, and (b) a grasp planner that picks a stable grasp from the shape alone |
| E2 | What does each step add? | Thumb-index copy vs our translation vs translation + RL |
| E3 | Which vision error hurts most? | Swap ground truth for estimates one at a time: hand, object pose, shape, scale |
| E4 | Does it generalize? | Training objects vs held-out objects |
| E5 | How much video is enough? | 1, 3, 10 and 30 clips per object |

E1 and E3 are the headline results.

**Be ready for a surprising E1.** Picking up a simple box with a gripper is easy enough that a planner may match us on success rate without any video. The human data should matter more for *which* grasp is sensible: a mug by its handle, a bottle by its body. So E1 also reports:

- how often the robot grasps the same part of the object as people do
- how much training each method needs to reach the same success rate
- results on the "handle, rim or grip" objects separately

---

## 9. Phases and exit gates

Each phase ends with a test. If it fails, we fix it or take the fallback before moving on. I have left out calendar estimates because they depend on your weekly hours.

| Phase | Build | Exit gate | If it fails |
|---|---|---|---|
| **0a. Scene** (done) | Panda, table, five simple items, wrist and third-person cameras. No human data | Scene is stable, both cameras see every item, every item can be lifted | – |
| **0b. Motion basics** (done for the ball) | Transformation matrices, degrees of freedom, forward and inverse kinematics, waypoints, quintic interpolation | Arm picks up each simple item from known positions using our own motion code | Check frames and joint limits |
| **BC v1. Exact labels** (done: 96 of 100 new positions) | Behavior cloning on 200 scripted ball pickups. Input: wrist image only. Action: gripper move over the next 200 ms plus jaw opening. Labels use the robot's exact gripper position | Picks up the ball from new random positions; success rate over 100 reported | Record varied starts, change the look-ahead time |
| **BC v2. State → action** (ball done: 100 of 100 from 3 to 200 demos) | The policy maps state to action instead of pictures to action. State: object seen from the gripper, tilt, height, jaw opening, and whether the object is held. (The gripper's own x, y and heading were tried and dropped: they tie pickups to places.) Action: change in the gripper's own pose, plus opening. Cameras are only used to work out the state, so human video and robot cameras do not have to match | Matches v1's 96 of 100 on the ball | Return-to-path training (done) |
| **BC v2a. Human motion, DexYCB's labels** (replay done: 4 of 5 soup can clips from subject 1) | Turn the labelled hand into gripper motion and train the state policy on it | Success rate from new can positions reported | More people's clips |
| **BC v2b. Human video only** (3D from three cameras done: hand within about 7 mm, can 3 mm and 3 degrees; trained on 8 clips from 2 people, told exactly where the can is, picks it up from home 186 of 192 times, 185 of them without knocking it first. The arm first moves to where a person's hand would start, using the clip whose can is most similar; without that step it knocks standing cans over) | The same, but hand and object come from three cameras' videos: hand joints triangulated, the can fitted to its outlines. DexYCB's labels are only used to grade them | Success rate compared with v2a | More clips of lying cans |
| **BC v2c. Robot finds the object itself** (done for the can: within 1 to 3 mm and 1 degree on replayed pickups) | Wrist color picture says which pixels are the can, depth gives 3D points there, and a can-sized cylinder is fitted to both. Joint angles give the gripper. One look takes 0.3 s on the Mac | Pickups compared with the simulator's exact state | Faster tracker |
| **0c. Human data** | MANO registration, DexYCB labels for one subject, clip format, viewer | Hand and object replay correctly in MuJoCo, and labels line up over the video | Fix coordinate frames before anything else |
| **1. Translate** | Panda scene, scripted lift, grasp translation for 3 objects | Scripted lift works; ≥ 80% of 20 clips give a reachable, collision-free grasp near the human's; replay success recorded | Loosen the match to the human's contact area; check object and table frames |
| **2. One expert** | Environment, PPO, one soup can clip | ≥ 80% success under small variations, trained on the Mac | Check grip force and friction; try the next-best grasp; then a cloud GPU |
| **3. Many experts** | Batch training, 3 → 14 objects | ≥ 60% of graspable clips produce a working expert | Drop thin or flat objects and record why |
| **4. General policy** | Distillation, E1, E4, E5 | Beats no-human RL at equal training budget; compared honestly with the grasp planner; held-out results reported either way | More variation, more clips, diffusion model |
| **5. Vision** | Full reconstruction, L1 → L2 → L3, E3 | ≥ 30% of L2 clips yield a working expert, and ≥ 5 objects learned from your own phone videos | Swap in NVIDIA's pipeline; use known meshes |
| **6. Stretch** | Camera-based policy, internet video, UR5e + Robotiq | Chosen later | – |

The percentages are targets I picked **[judgment]**. For scale, C2Dex's 57.78% on DexYCB is the best end-to-end number I found. It uses a multi-finger hand and a different success test, so treat it as rough context.

**Phase 4 is a complete project on its own**: a robot that learned to grasp from human motion data. Phase 5 makes it learn from ordinary video.

---

## 10. Risks

| Risk | Likelihood | Response |
|---|---|---|
| Vision errors compound across stages | High | The L0–L4 ladder, joint cleanup, quality gate, E3 |
| Wrong object size from one camera | High | Reference card, outline matching, size variation in training |
| Human grasp has no two-finger equivalent | High | Score many candidate grasps; allow "not graspable"; report the rate |
| Videos add little over a grasp planner | Medium | Measure grasp choice and training cost, not just success; include handled objects |
| RL exploits the simulator (e.g. pinning the object using mesh overlap) | High | Watch videos of every "success"; penalize overlap; retest with a smaller timestep |
| The hand hides the object at the key moment | High | Pre-contact shape, constant-contact assumption |
| Conflicting vision model installs | High | Separate environment per model, communicating by files |
| Contact settings need long tuning | Medium | Scripted-grasp test before RL; realistic grip force |
| Mac too slow once overhead is included | Medium | Measured in Phase 2; the same models run on GPU |
| Scope creep | Medium | One arm, one human hand, rigid objects, pick-up only, until Phase 4 is done |

### Licensing

Fine for a personal learning project, but **the full pipeline as planned is non-commercial**:

- DexYCB data and SPIDER code are CC BY-NC.
- WiLoR's models are CC BY-NC-ND.
- FoundationPose is limited to non-commercial use.
- MANO requires registration and has its own license.
- SAM 3 and SAM 3D use Meta's custom license.

Never commit datasets, MANO files or model weights. Your GitHub repository is **public**, so `.gitignore` must cover these before any data is downloaded.

---

## 11. Repository layout

```text
HumanDataRobotics/
├── PLAN.md
├── configs/             # datasets, robots, rewards, splits
├── src/hdr/
│   ├── data/            # DexYCB and HO-Cap loaders, clip format
│   ├── perception/      # one thin wrapper per vision model
│   ├── reconstruct/     # joint cleanup, quality gate
│   ├── retarget/        # human grasp → gripper grasp, arm motion
│   ├── sim/             # MuJoCo scenes and environment
│   ├── learn/           # PPO, distillation
│   └── eval/            # metrics, experiments
├── scripts/             # one command per stage
├── tests/               # coordinate frames, file format, physics checks
└── data/                # git-ignored
```

**Tools:** `uv` with Python 3.12, PyTorch, MuJoCo, mink, CoACD, trimesh, a 3D viewer (viser or Rerun), and Weights & Biases or TensorBoard. Your Mac currently has only Python 3.13–3.15 and no `uv`; robotics packages often lag new Python releases.

---

## 12. Decisions

**Settled**

| Question | Answer |
|---|---|
| Dexterous hand or gripper? | Gripper on a robot arm |
| Own code or NVIDIA's pipeline? | Our own; theirs is a reference and a fallback for vision |
| External SSD? | Available, 1.2 TB free. Datasets go there; code stays in the repo |
| Which camera view? | Both: one on the wrist, one fixed third-person. This is a common pairing: the wrist sees the grasp, the fixed view sees the scene |
| What comes first? | A simple scene and hand-written motion, before any human data |

**Still open**

| # | Question | My default | What would change it |
|---|---|---|---|
| 1 | Panda, or UR5e with Robotiq gripper? | Panda | You have a specific real robot in mind |
| 2 | Ground-truth data before video? | Yes | You care mainly about the vision half |
| 3 | Is about $30 of GPU rental acceptable in Phase 5? | Yes | You have access to a 48 GB NVIDIA GPU |
| 4 | Any plan for a real robot or commercial use? | No to both | Either would change the robot, simulator or models |

**Next step:** Phase 0b, motion basics. No downloads or accounts are needed until Phase 0c.

---

## 13. Not yet verified

- Full RL speed on the Mac, including policy updates and rewards
- Actual GPU memory for SAM 3.1, FoundationPose and WiLoR on our clips
- How accurate FoundationPose is with estimated rather than sensor depth
- How many DexYCB clips contain a natural lift
- How many human grasps have a usable two-finger equivalent (Phase 1 measures this)
- The Panda gripper's real force limits, to set the simulated grip
- DexYCB's table and gravity calibration format
- HOT3D and HOI4D licenses and sizes
