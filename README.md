![](res/logo.png)
--------------------------------------------------------------------------------
SoundSpaces is a realistic acoustic simulation platform for audio-visual embodied AI research. From audio-visual navigation, audio-visual exploration to echolocation and audio-visual floor plan reconstruction, this platform expands embodied vision research to a broader scope of topics.

<p align="center"><a href="https://youtu.be/4uiptTUyq30">
  <img src="res/soundspaces-demo.gif"  height="400"></a>
<br>
Click on the gif to view the video. Listen with headphones to hear the spatial sound properly!
</p>

[comment]: <> ([<img src="https://i.imgur.com/BdhXQaZ.png" width="80%">]&#40;https://youtu.be/4uiptTUyq30&#41;)
[comment]: <> (Presentation videos can be found at our [project page]&#40;http://vision.cs.utexas.edu/projects/audio_visual_navigation/&#41;.)

## Motivation
Moving around in the world is naturally a multisensory experience, but today's embodied agents are deaf---restricted to solely their visual perception of the environment. We introduce audio-visual navigation for complex, acoustically and visually realistic 3D environments. We further build *SoundSpaces*: a first-of-its-kind dataset of audio renderings based on geometrical acoustic simulations for two sets of publicly available 3D environments (Matterport3D and Replica), and we instrument [Habitat](https://github.com/facebookresearch/habitat-api/blob/master/README.md) to support the new sensor, making it possible to insert arbitrary sound sources in an array of real-world scanned environments.

## Citing SoundSpaces
If you use the SoundSpaces platform in your research, please cite the following [paper](https://arxiv.org/pdf/1912.11474.pdf):
```
@inproceedings{chen22soundspaces2,
  title     =     {SoundSpaces 2.0: A Simulation Platform for Visual-Acoustic Learning},
  author    =     {Changan Chen and Carl Schissler and Sanchit Garg and Philip Kobernik and Alexander Clegg and Paul Calamia and Dhruv Batra and Philip W Robinson and Kristen Grauman},
  booktitle =     {NeurIPS 2022 Datasets and Benchmarks Track},
  year      =     {2022}
}
@inproceedings{chen20soundspaces,
  title     =     {SoundSpaces: Audio-Visual Navigaton in 3D Environments},
  author    =     {Changan Chen and Unnat Jain and Carl Schissler and Sebastia Vicenc Amengual Gari and Ziad Al-Halah and Vamsi Krishna Ithapu and Philip Robinson and Kristen Grauman},
  booktitle =     {ECCV},
  year      =     {2020}
}
```
If you use any of the 3D scene assets (Matterport3D, Replica, HM3D, Gibson, etc.), please make sure you cite these papers as well!

## Installation 
Follow the [step-by-step installation guide](INSTALLATION.md) to install the repo.

## Usage
This repo renders audio-visual observations with high acoustic and spatial correspondence. 
It supports various visual-acoustic learning tasks, including audio-visual embodied navigation, acoustics prediction from egocentric observations, etc.
In this repo, we provide code for training and evaluating audio-visual navigation agents. 
For other downstream tasks, please check out each paper's respective repo, 
e.g., [visual acoustic matching](https://github.com/facebookresearch/visual-acoustic-matching) 
and [audio-visual dereverberation](https://github.com/facebookresearch/learning-audio-visual-dereverberation).

Below we show some example commands for training and evaluating AudioGoal with depth sensor on Replica. 
1. Training
```
python ss_baselines/av_nav/run.py --exp-config ss_baselines/av_nav/config/audionav/replica/train_telephone/audiogoal_depth.yaml --model-dir data/models/replica/audiogoal_depth
```
2. Validation (evaluate each checkpoint and generate a validation curve)
```
python ss_baselines/av_nav/run.py --run-type eval --exp-config ss_baselines/av_nav/config/audionav/replica/val_telephone/audiogoal_depth.yaml --model-dir data/models/replica/audiogoal_depth
```
3. Test the best validation checkpoint based on validation curve
```
python ss_baselines/av_nav/run.py --run-type eval --exp-config ss_baselines/av_nav/config/audionav/replica/test_telephone/audiogoal_depth.yaml --model-dir data/models/replica/audiogoal_depth EVAL_CKPT_PATH_DIR data/models/replica/audiogoal_depth/data/ckpt.XXX.pth
```
4. Generate demo video with audio
```
python ss_baselines/av_nav/run.py --run-type eval --exp-config ss_baselines/av_nav/config/audionav/replica/test_telephone/audiogoal_depth.yaml --model-dir data/models/replica/audiogoal_depth EVAL_CKPT_PATH_DIR data/models/replica/audiogoal_depth/data/ckpt.220.pth VIDEO_OPTION [\"disk\"] TASK_CONFIG.SIMULATOR.USE_RENDERED_OBSERVATIONS False TASK_CONFIG.TASK.SENSORS [\"POINTGOAL_WITH_GPS_COMPASS_SENSOR\",\"SPECTROGRAM_SENSOR\",\"AUDIOGOAL_SENSOR\"] SENSORS [\"RGB_SENSOR\",\"DEPTH_SENSOR\"] EXTRA_RGB True TASK_CONFIG.SIMULATOR.CONTINUOUS_VIEW_CHANGE True DISPLAY_RESOLUTION 512 TEST_EPISODE_COUNT 1
```
5. Interactive demo
```
python scripts/interactive_demo.py
```
6. ***[New]*** Training continuous navigation agent
```
python ss_baselines/av_nav/run.py --exp-config ss_baselines/av_nav/config/audionav/mp3d/train_telephone/audiogoal_depth_ddppo.yaml --model-dir data/models/ss2/mp3d/dav_nav CONTINUOUS True
```

## Evaluate a trained Replica checkpoint

Submit an evaluation job on MetaCentrum:
```
qsub -v TRAIN_EPISODES=1000 eval_baseline_ss1.sh
```
The script uses the latest checkpoint in `data/models/replica_audiogoal_depth_ss1` by default, evaluates a 1,000-episode training subset, and evaluates the available `val_telephone` and `test_telephone` splits. The complete training split has 106,818 episodes; set `TRAIN_EPISODES=106818` to evaluate all of them. Per-episode JSON, TensorBoard logs, CSV/JSON summaries, and an optional `evaluation_metrics.png` are saved under the model's `evaluations/` directory. Matplotlib is only needed for the graph. See [eval_baseline_ss1.sh](eval_baseline_ss1.sh) and [summarize_av_nav_eval.py](scripts/summarize_av_nav_eval.py).

For a quick smoke test that uses one validation episode from one Replica scene, submit [eval_baseline_ss1_smoke.sh](eval_baseline_ss1_smoke.sh):
```
qsub eval_baseline_ss1_smoke.sh
```
It defaults to `apartment_2`, one episode, one worker, and the latest checkpoint. It stages only that scene and its local inputs (the RIR directory remains a shared-storage symlink). Override `SCENE`, `EPISODES`, `MODEL_DIR`, or `CHECKPOINT` with `qsub -v`, for example `qsub -v MODEL_DIR=/path/to/model,EPISODES=1 eval_baseline_ss1_smoke.sh`.

## Train and evaluate AV-WaN profiles

Use the same `PROFILE` value with [train_ss1.sh](train_ss1.sh) and [eval_ss1.sh](eval_ss1.sh). `heard` trains on `train_telephone` and evaluates on all three splits: `train_telephone`, `val_telephone`, and `test_telephone`. `unheard` trains on `train_multiple` and evaluates on `train_multiple`, `val_multiple_unheard`, and `test_multiple_unheard`.

For example, train and evaluate all unheard splits:
```
qsub -v PROFILE=unheard train_ss1.sh
qsub -v PROFILE=unheard eval_ss1.sh
```
The evaluation job defaults to at most 1,000 episodes from the train split and all episodes from validation and test. Set `TRAIN_EVAL_EPISODES` to change the train-split cap; `EPISODES` sets the same cap for all three splits. Smoke mode evaluates one episode with one worker from each split. `EVAL_DATASET=matterport` selects Matterport3D. Set `MODEL_FOLDER` to a model folder name, or use `NAME` with the same suffix as [train_ss1.sh](train_ss1.sh). `MODEL_DIR` remains available to provide the full model path, and `CHECKPOINT` can select a specific checkpoint. Set `TRAIN_MODEL=av_wan_stereo` when evaluating that model variant. Per-episode JSON and TensorBoard logs are saved in separate split subdirectories; combined summary reports are saved under the model's `evaluations/` directory.

## SoundSpaces 1.0
We provide acoustically realistic audio renderings for Replica and Matterport3D datasets. 
The audio renderings exist in the form of pre-rendered room impulse responses (RIR), which allows 
users to convolve with any source sounds they wish during training. 
See [dataset](soundspaces/README.md) for more details.  
Note that we do not open source the rendering code at this time.

## SoundSpaces 2.0
SoundSpaces 2.0 is a fast, continuous, configurable and generalizable audio-visual simulation platform that allows
users to render sounds for arbitrary spaces and environments. 
As a result of rendering accuracy improvements, the rendered IRs are different from SoundSpaces 1.0.
Check out the [jupyter notebook](examples/soundspaces2_quick_tutorial.ipynb) for a quick tutorial. The documentation of the APIs can be found [here](SoundSpaces2.md).

## Contributing
See the [CONTRIBUTING](CONTRIBUTING.md) file for how to help out.

## License
SoundSpaces is CC-BY-4.0 licensed, as found in the [LICENSE](LICENSE) file.

The trained models and the task datasets are considered data derived from the correspondent scene datasets.
- Matterport3D based task datasets and trained models are distributed with [Matterport3D Terms of Use](http://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf) and under [CC BY-NC-SA 3.0 US license](https://creativecommons.org/licenses/by-nc-sa/3.0/us/).
- Replica based task datasets, the code for generating such datasets, and trained models are under [Replica license](https://github.com/facebookresearch/Replica-Dataset/blob/master/LICENSE).
