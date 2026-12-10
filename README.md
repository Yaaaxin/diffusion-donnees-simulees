# diffusion-donnees-simulees

Course project for *Apprentissage Profond* (M2 Math&AS, UVSQ / Paris-Saclay), on the topic "Modèle de diffusion pour générer des images".

A small DDPM trained first on MNIST, then on simulated images where the true law is known : one disk per image, with a radius r and an intensity a that come from a bivariate normal law. Because we know the truth, we can measure the bias and the variability of what the model learned, in function of the number of training images, and also check if it just copy the training set. As an optional part, SDEdit is used like an inverse problem to get credible intervals for r, and we check if they are calibrated.

## Why simulated data

Usually you judge a generative model by looking at the images, and the denoising loss alone don't say much about the quality. Here the law of the data is known, so the generated images can be checked with numbers : means, standard deviations and correlation of (r, a), compared to the truth. It's the same idea than testing an inference method on simulated data before using it on real data, you know the answer so you can see the bias.

## How to run

**On Colab** : open [the notebook](https://colab.research.google.com/github/Yaaaxin/diffusion-donnees-simulees/blob/main/notebooks/ddpm_simulated_disks.ipynb), choose a GPU runtime and run all the cells. The first cell mount Google Drive (so the results are not lost at the end of the session) and clone this repo. With the default settings it takes about 55 min on a free T4. The notebook in the repo is saved with all the outputs of this run.

**On a server or your own machine** :

```
git clone https://github.com/Yaaaxin/diffusion-donnees-simulees.git
cd diffusion-donnees-simulees
pip install -r requirements.txt
python run_experiment.py --quick      # only to check that it run (about 30 s on a laptop CPU)
python run_experiment.py              # full experiment, results go in results/
python run_experiment.py --cpu        # lighter version (smaller network, less steps) if you have no GPU
```

Some options : `--parts baseline,sweep,sdedit` (and `--parts validation` for the choice of the training length and the sampler on a validation set), `--n-list 100,500,2000,5000`, `--reps 0,1`, `--exp-steps 4000`, `--baseline-data mnist|cifar_auto|disks`. The hardware and the training times are saved in `results/log.json`, the numbers in csv files and the plots in `results/figures/`.

## What is inside

```
ddpm_sim/
  diffusion.py     # noise schedule, loss, DDPM and DDIM sampling
  unet.py          # small U-Net with time embedding
  train.py         # training loop with EMA of the weights
  disks.py         # simulated disks, the estimator of (r, a), bootstrap
  experiments.py   # the 4 parts : reference, baseline, effect of N, SDEdit
  validation.py    # choice of training length and sampler on validation, check on test
  plots.py         # all the figures
  config.py        # all the settings
notebooks/
  ddpm_simulated_disks.ipynb   # runs everything with explanations (saved with outputs)
figures/           # the figures of the run below
run_experiment.py  # same thing without notebook
```

## The experiment

- **A. Baseline** : DDPM on MNIST (32 x 32), and DDPM with 1000 steps vs DDIM with 50 steps on the same seed.
- **B. Estimator** : before judging the generator, check that (r, a) can be read on a true image. The estimator on true images gives the reference level, which is what a perfect generator would give.
- **C. Amount of data** : N = 100, 500, 2000, 5000 training images, 2 repetitions each (new data and new seed), same number of training steps. For each model : bias of the 5 statistics compared to the reference with bootstrap CIs, variability between repetitions, and a memorization ratio (distance to the nearest training image / distance to the nearest validation image).
- **D. SDEdit (optional)** : the observation is y = x + 0.4 noise. Starting the reverse process at the step t* where the noise level match, gives samples of p(x | y) if the network is perfect. 90 % credible intervals for r, and their coverage on 50 test images, for a prior learned with N = 100 and with N = 5000.

## Results

Full run with the default settings on Colab (Tesla T4) : about 55 min in total, 14 min for the MNIST baseline (6000 steps) and 4.5 min for each of the 8 models on the disks (4000 steps each).

### A. Baseline on MNIST

![baseline](figures/baseline_mnist.png)

DDPM with 1000 steps gives clean digits (8.5 s for 25 images). DDIM with 50 steps is about 20 times faster (0.4 s) but a lot of digits are broken, so with this small model the fast sampler cost quality.

### B. The estimator

On true images the estimator is almost perfect : the error on r is −0.0003 ± 0.04 pixel and a is exact. So the reference level is the same than the true parameters (mean of r 6.98, std of r 1.49, mean of a 0.599, std of a 0.120, ρ 0.599).

### C. Effect of the amount of data N

![examples](figures/examples_N.png)

![bias](figures/bias_N.png)

Mean over the 2 repetitions (reference in the last line) :

| N | valid images | mean of r | std of r | mean of a | std of a | ρ | memorization ratio |
|---|---|---|---|---|---|---|---|
| 100 | 98.5 % | 7.10 | 1.56 | 0.605 | 0.125 | **0.715** | **0.87** |
| 500 | 98.6 % | 7.27 | 1.58 | 0.614 | 0.142 | 0.604 | 0.97 |
| 2000 | 98.5 % | 7.26 | 1.59 | 0.616 | 0.139 | 0.578 | 0.97 |
| 5000 | 99.0 % | 7.31 | 1.60 | 0.617 | 0.142 | 0.603 | 1.01 |
| reference | 100 % | 6.98 | 1.49 | 0.599 | 0.120 | 0.599 | ≈ 1 |

What I see :

- Almost all generated images are a valid disk (97.5 to 99.5 %).
- There is a small **systematic bias** : r is too big of about 0.3 pixel (≈ 4 %) and the std of r is a bit too big, and for N ≥ 500 the std of a is 15 to 20 % too big. It don't go away when N grows, so it come from the model or the sampling (training budget, DDIM with 100 steps), not from the amount of data.
- What N changes is mostly the **variability**. With N = 100 the two repetitions give a mean of r of 6.76 and 7.43 : each model follow its own training set (6.55 and 7.05), it learn the sample more than the law.
- The **correlation** is well learned for N ≥ 500 (0.57 to 0.62 for a true value of 0.60). With N = 100 both models give 0.715, even if their training sets have 0.63 and 0.61, so the model make the link between r and a too strong.
- **Memorization** : with N = 100 the generated images are closer to the training set than to new images (ratio 0.87, about 10 % are near copies against 2 to 4 % for the other N). With N = 5000 the ratio is 1.01, like for new true images.

![memorization](figures/memorization_joint_law.png)

### D. SDEdit and credible intervals

![sdedit](figures/sdedit_t0.png)

The noise σ = 0.4 of the observation match the step t* = 117. Starting from t0 = t* (or below), the reconstructions keep the disk and the uncertainty is only on its border. With a bigger t0 the prior takes over : at t0 = 702 the position of the disk is completely lost.

Coverage of the 90 % credible intervals of r, on 50 test images with 30 reconstructions each (t0 = t*) :

| prior learned with | coverage | mean width |
|---|---|---|
| N = 100 | 0.60 | 0.27 pixel |
| N = 5000 | 0.88 | 0.26 pixel |

With N = 5000 the intervals are almost calibrated (0.88 for 0.90). With N = 100 they have the same width but they miss the truth 40 % of the time : with few data the prior is not good and the intervals are too confident.

### E. Where does the bias come from ? Choice on a validation set

In parts C and D the training length (4000 steps) and the sampler (DDIM 100 steps) were fixed at the begining, they were not chosen on data. So we did a small extra study (`python run_experiment.py --parts validation`, about 20 min on the T4). With N = 5000 we train one model for 8000 steps and keep a copy after 2000, 4000 and 8000 steps. Each copy generate 1000 images with DDIM 50, 100, 250 steps and with DDPM 1000 steps (12 settings). Each setting get a score : the sum of the 5 gaps to a **validation reference** (new true images), divided by σr or σa (smaller is better). The best setting is checked only once at the end, with new generations and an other **test reference**.

![validation](figures/validation.png)

- The training length matters the most : after 2000 steps the disks are 1.6 pixel too big, after 8000 steps only +0.09 (with DDIM).
- The number of DDIM steps almost don't matter (50, 100 and 250 give the same score, the differences are smaller than the noise of the generation).
- DDPM is better than DDIM, mostly for the spread : with DDIM the std of r is 9 to 15 % too big, with DDPM it is close to the reference. But DDPM is 10 times slower (131 s against 13 s for 1000 images).

Best on validation : **8000 steps + DDPM** (score 0.163). On the test :

| | test reference | chosen (8000 steps, DDPM) | parts C and D (4000 steps, DDIM 100) |
|---|---|---|---|
| score | 0 | **0.184** | 0.767 |
| mean of r | 6.982 | 7.141 [7.048, 7.226] | 7.423 [7.323, 7.521] |
| std of r | 1.506 | 1.492 [1.426, 1.553] | 1.636 [1.564, 1.705] |
| mean of a | 0.599 | 0.600 [0.593, 0.607] | 0.627 [0.619, 0.636] |
| std of a | 0.121 | 0.117 [0.111, 0.122] | 0.138 [0.131, 0.144] |
| ρ | 0.602 | 0.628 [0.591, 0.662] | 0.605 [0.562, 0.646] |

With the chosen setting 4 of the 5 CIs contain the test reference. Only the mean of r is still too big, +0.16 pixel instead of about +0.3 in part C. So the systematic bias of part C come mostly from a too short training, and a bit from DDIM. We did not run again C and D with the new setting (no time), but the comparisons between N stay ok because all the models there use the same setting.

### Limits

Only 2 repetitions per N and one architecture. Parts C and D use the setting fixed before the validation study. The validation study uses one model and 8000 steps is the edge of the grid (the loss still goes down). The data are toy images, the estimator is simple, and each credible interval comes from only 30 samples.

## Sources

- J. Ho, A. Jain, P. Abbeel, *Denoising Diffusion Probabilistic Models*, 2020. https://arxiv.org/abs/2006.11239
- J. Song, C. Meng, S. Ermon, *Denoising Diffusion Implicit Models*, 2021. https://arxiv.org/abs/2010.02502
- C. Meng et al., *SDEdit*, 2021. https://arxiv.org/abs/2108.01073
- Hugging Face diffusers tutorial : https://huggingface.co/docs/diffusers/tutorials/basic_training
