# ExerciseNET – Physical Exercise Technique Assessment

**3D human motion analysis and anomaly detection using conditional LSTM and BiLSTM autoencoders.**

This project was developed as a diploma thesis during the Deep Neural Networks postgraduate programme at Warsaw University of Technology (2024). The aim was to investigate whether recurrent neural networks can learn typical exercise motion patterns and identify deviations that indicate incorrect exercise technique.

<p align="center">
  <img src="./assets/squat-demo.gif" alt="Animated comparison of artificially distorted and original squat motion" width="750"/>
  <br>
  <em>Fig. 1. Squat motion in 3D – artificially introduced posture error (left) and original reference motion (right).</em>
</p>

The project includes a custom biomechanical feature extraction pipeline, conditional recurrent autoencoders, exercise-specific anomaly simulation, and an experimental comparison of model architectures and training parameters.

**Technologies:** Python, PyTorch, NumPy, SciPy, scikit-learn, Matplotlib, Seaborn and YAML.

<h3>1. Dataset and system concept</h3>

The project uses the [MM-Fit dataset](https://github.com/KDMStromback/mm-fit), which contains multimodal recordings of fitness activities. The input to the system consists of sequences of 3D coordinates representing 17 human body keypoints at 30 frames per second, together with the corresponding exercise labels.

Nine exercise types were evaluated: squats, dumbbell shoulder presses, lunges, dumbbell rows, sit-ups, triceps extensions, biceps curls, lateral shoulder raises and jumping jacks.

The system processes motion in the following stages:

```mermaid
flowchart LR
    A[17 3D body keypoints] --> B[Feature extraction]
    B --> C[89 motion features per frame]
    C --> D[Conditional recurrent autoencoder]
    E[11-class exercise label] --> D
    D --> F[Reconstructed features]
    C --> G[Reconstruction error]
    F --> G
    G --> H[Anomaly decision]
```

<h3>2. Biomechanical feature extraction</h3>

A custom feature extractor was implemented to convert raw body keypoints into 89 numerical features per frame. The features describe limb symmetry relative to a body-centred plane, joint angles, keypoint displacement trajectories, and gravity-related angles derived from the estimated centre of mass and support points.

| ![Body symmetry](./assets/symmetry.png) | ![Joint angle calculation](./assets/joint-angles.png) |
|:--:|:--:|
| *Fig. 2. Symmetry plane and projected limb vectors.* | *Fig. 3. Angles between adjacent body segments during a squat.* |

<p align="center">
  <img src="./assets/trajectory.png" alt="Motion trajectories of skeletal keypoints" width="480"/>
  <br>
  <em>Fig. 4. Keypoint displacement vectors between consecutive frames.</em>
</p>

<h3>3. Conditional LSTM and BiLSTM autoencoders</h3>

The recurrent autoencoder learns to reconstruct sequences of motion features. The encoder compresses each sequence into a latent representation, and the decoder reconstructs the original feature sequence. An 11-dimensional one-hot activity vector conditions the encoder and decoder on the exercise type.

Two main architectures were compared: a conventional LSTM autoencoder and a bidirectional LSTM (BiLSTM) autoencoder. The bidirectional approach processes motion in both temporal directions. A BiLSTM variant with dropout was also implemented to investigate regularisation.

<p align="center">
  <img src="./assets/lstm.png" alt="Conditional LSTM autoencoder architecture" width="850"/>
  <br>
  <em>Fig. 5. Conditional LSTM autoencoder architecture (30 frames, batch size 64, embedding size 1024).</em>
</p>

<p align="center">
  <img src="./assets/bilstm.png" alt="Conditional BiLSTM autoencoder architecture" width="850"/>
  <br>
  <em>Fig. 6. Conditional BiLSTM autoencoder architecture.</em>
</p>

<p align="center">
  <img src="./assets/bilstm-dropout.png" alt="Conditional BiLSTM autoencoder with dropout architecture" width="850"/>
  <br>
  <em>Fig. 7. BiLSTM variant with dropout between recurrent layers.</em>
</p>

<h3>4. Simulation and detection of incorrect exercise technique</h3>

To evaluate anomaly detection, exercise-specific distortions were introduced into selected sequences by modifying skeletal keypoints. The transformations simulate examples of poor technique, including excessive bending of the torso and departures from typical limb motion. Original and altered sequences provide paired reference and anomaly examples for evaluation.

The trained model reconstructs the input features and computes a reconstruction error. The error is smoothed across neighbouring frames and compared with an exercise-specific threshold to flag unusual motion.

| ![Incorrect and original squat](./assets/squats.png) | ![Incorrect and original sit-up](./assets/situps.png) |
|:--:|:--:|
| *Fig. 8. Squat technique comparison.* | *Fig. 9. Sit-up technique comparison.* |

| ![Incorrect and original biceps curl](./assets/bicep-curls.png) | ![Incorrect and original lateral raise](./assets/lateral-raises.png) |
|:--:|:--:|
| *Fig. 10. Biceps curl technique comparison.* | *Fig. 11. Lateral shoulder raise technique comparison.* |

<p align="center">
  <img src="./assets/jumping-jacks.png" alt="Distorted and original jumping jack motion" width="700"/>
  <br>
  <em>Fig. 12. Jumping jack technique comparison.</em>
</p>

<h3>5. Training and model optimisation</h3>

Experiments investigated sequence lengths of 10, 30 and 60 frames, embedding sizes from 128 to 1024, and the influence of dropout. At 30 FPS, these sequence lengths correspond to approximately 0.33, 1 and 2 seconds of motion.

| ![Validation loss for 10 frames](./assets/validation-10.png) | ![Validation loss for 30 frames](./assets/validation-30.png) |
|:--:|:--:|
| *Fig. 13. Validation loss for a 10-frame sequence.* | *Fig. 14. Validation loss for a 30-frame sequence.* |

<p align="center">
  <img src="./assets/validation-60.png" alt="Validation loss for 60-frame sequences" width="650"/>
  <br>
  <em>Fig. 15. Validation loss for a 60-frame sequence.</em>
</p>

<h3>6. Experimental results</h3>

The best overall results were obtained with the conditional BiLSTM autoencoder using 60-frame sequences, an embedding size of 1024 and no dropout. It achieved **77.5% mean accuracy across nine exercise types** in the thesis evaluation. The highest exercise-specific score among the tested configurations was 84.0% for biceps curls using the 60-frame BiLSTM with dropout of 0.3.

<p align="center">
  <img src="./assets/results.png" alt="Accuracy comparison for selected LSTM and BiLSTM configurations over nine exercises" width="850"/>
  <br>
  <em>Fig. 16. Accuracy comparison for selected configurations (replotted from the diploma thesis).</em>
</p>

| Exercise | BiLSTM, 60 frames, dropout 0.0 | BiLSTM, 60 frames, dropout 0.3 |
|:--|--:|--:|
| Squats | 78.3% | 79.1% |
| Dumbbell shoulder press | 82.6% | 79.2% |
| Lunges | 82.2% | 82.3% |
| Dumbbell rows | 72.2% | 73.0% |
| Sit-ups | 80.0% | 73.2% |
| Triceps extensions | 75.5% | 72.9% |
| Biceps curls | 83.0% | 84.0% |
| Lateral shoulder raises | 76.2% | 74.1% |
| Jumping jacks | 67.3% | 69.1% |
| **Mean accuracy** | **77.5%** | **76.3%** |

Longer sequences improved detection accuracy, despite the shorter sequences producing lower reconstruction errors during training. LSTM and BiLSTM achieved broadly similar results at shorter sequence lengths. The evaluation was limited by noise and errors in the skeletal data, and the push-up class was excluded due to unreliable pose estimates. The reported accuracy concerns the experimental dataset with artificially introduced anomalies.

<h3>7. Repository structure</h3>

| File or directory | Purpose |
|:--|:--|
| `Date_Infinite_rep/Dataset/` | Dataset loading, feature assembly and exercise-specific transformations |
| `Date_Infinite_rep/Model/` | LSTM and BiLSTM autoencoder implementations |
| `Date_Infinite_rep/features_extractor.py` | Custom 3D motion feature computation |
| `Date_Infinite_rep/train_loop.py` | Model training and validation |
| `Date_Infinite_rep/test_loop.py` | Model evaluation |
| `Date_Infinite_rep/demo.py` | Anomaly detection experiments and visualisation |
| `Date_Infinite_rep/plotting3D.py` | Skeleton animation and diagnostic plots |
| `configs/` | Dataset paths and model hyperparameters |
| `benchmark_cpu_gpu.py` | CPU and GPU performance benchmarking |

The scripts require the MM-Fit data and configuration of the dataset, output and model checkpoint paths for the local environment. The demonstration uses a trained model checkpoint.

<h3>8. Authors and references</h3>

**Authors:** Adam Śliwiński and Artur Waniewski  
**Supervisor:** Grzegorz Gwardys  
**Institution:** Warsaw University of Technology, Institute of Radioelectronics and Multimedia Technology  
**Programme:** Deep Neural Networks – Applications in Digital Media, 2024

- [MM-Fit dataset download](https://drive.google.com/file/d/1c2tw7-KdGG9dktPi1eAMjai4p9cOiF0k/view?usp=sharing)
- [MM-Fit source repository](https://github.com/KDMStromback/mm-fit)
- Strömbäck, D., Huang, S., and Radu, V. (2020). *MM-Fit: Multimodal Deep Learning for Automatic Exercise Logging across Sensing Devices*. [DOI](https://doi.org/10.1145/3432701)

Figures are sourced from the project authors' diploma thesis and motion visualisations. The architecture diagrams are reproduced from the diploma thesis with English figure captions. The accuracy chart uses the numerical results reported in the thesis.
