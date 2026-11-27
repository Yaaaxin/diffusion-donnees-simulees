# diffusion-donnees-simulees

Course project for *Apprentissage Profond* (M2 Math&AS, UVSQ / Paris-Saclay), on the topic "Modèle de diffusion pour générer des images".

A small DDPM trained first on MNIST, then on simulated images where the true law is known : one disk per image, with a radius r and an intensity a that come from a bivariate normal law. Because we know the truth, we can measure the bias and the variability of what the model learned, in function of the number of training images, and also check if it just copy the training set. As an optional part, SDEdit is used like an inverse problem to get credible intervals for r, and we check if they are calibrated.

## Why simulated data

Usually you judge a generative model by looking at the images, and the denoising loss alone don't say much about the quality. Here the law of the data is known, so the generated images can be checked with numbers : means, standard deviations and correlation of (r, a), compared to the truth. It's the same idea than testing an inference method on simulated data before using it on real data, you know the answer so you can see the bias.

## How to run

**On Colab** : open [the notebook](https://colab.research.google.com/github/Yaaaxin/diffusion-donnees-simulees/blob/main/notebooks/ddpm_simulated_disks.ipynb), choose a GPU runtime and run all the cells. The first cell clone this repo.

**On a server or your own machine** :

```
git clone https://github.com/Yaaaxin/diffusion-donnees-simulees.git
cd diffusion-donnees-simulees
pip install -r requirements.txt
python run_experiment.py --quick      # only to check that it run (about 30 s on a laptop CPU)
python run_experiment.py              # full experiment, results go in results/
```

Some options : `--parts baseline,sweep,sdedit`, `--n-list 100,500,2000,5000`, `--reps 0,1`, `--exp-steps 4000`, `--baseline-data mnist|cifar_auto|disks`. The hardware and the training times are saved in `results/log.json`, the numbers in csv files and the plots in `results/figures/`.

## What is inside

```
ddpm_sim/
  diffusion.py     # noise schedule, loss, DDPM and DDIM sampling
  unet.py          # small U-Net with time embedding
  train.py         # training loop with EMA of the weights
  disks.py         # simulated disks, the estimator of (r, a), bootstrap
  experiments.py   # the 4 parts : reference, baseline, effect of N, SDEdit
  plots.py         # all the figures
  config.py        # all the settings
notebooks/
  ddpm_simulated_disks.ipynb   # runs everything with explanations
run_experiment.py  # same thing without notebook
```

## The experiment

- **A. Baseline** : DDPM on MNIST (32 x 32), and DDPM with 1000 steps vs DDIM with 50 steps on the same seed.
- **B. Estimator** : before judging the generator, check that (r, a) can be read on a true image. The estimator on true images gives the reference level, which is what a perfect generator would give.
- **C. Amount of data** : N = 100, 500, 2000, 5000 training images, 2 repetitions each (new data and new seed), same number of training steps. For each model : bias of the 5 statistics compared to the reference with bootstrap CIs, variability between repetitions, and a memorization ratio (distance to the nearest training image / distance to the nearest validation image).
- **D. SDEdit (optional)** : the observation is y = x + 0.4 noise. Starting the reverse process at the step t* where the noise level match, gives samples of p(x | y) if the network is perfect. 90 % credible intervals for r, and their coverage on 50 test images, for a prior learned with N = 100 and with N = 5000.

## Status

- [x] all the code runs end to end (quick mode)
- [ ] full run on GPU
- [ ] results and figures in this README

## Sources

- J. Ho, A. Jain, P. Abbeel, *Denoising Diffusion Probabilistic Models*, 2020. https://arxiv.org/abs/2006.11239
- J. Song, C. Meng, S. Ermon, *Denoising Diffusion Implicit Models*, 2021. https://arxiv.org/abs/2010.02502
- C. Meng et al., *SDEdit*, 2021. https://arxiv.org/abs/2108.01073
- Hugging Face diffusers tutorial : https://huggingface.co/docs/diffusers/tutorials/basic_training
