# Spotter: An Unlearning Framework Against Over-Unlearning and Prototypical Relearning Attacks
<p align="center">
Official implementation of <strong>Unlearning’s Blind Spots: Over-Unlearning and Prototypical Relearning Attack</strong>
</p>


<p align="center">
  <!--img src="https://github.com/Seung-B/FL-OpenPSG/assets/14955366/cdc892e9-9c9c-451c-a86f-53af9a8f81af" align="center" width="95%"-->

  <p align="center">
  <a href="https://arxiv.org/pdf/2506.01318" target="_blank">
    <img src="https://img.shields.io/badge/Paper-ICML%202026-b31b1b?style=flat-square">
  </a>
  <a href="https://icml.cc/virtual/2026/poster/63385" target="_blank">
    <img src="https://img.shields.io/badge/Virtual%20Poster-ICML-4C8EDA?style=flat-square">
  </a>
  <img src="https://img.shields.io/github/stars/Seung-B/Spotter-Unlearning?style=social">
</p>

<img width="1459" height="647" alt="image" src="https://github.com/user-attachments/assets/a20ea01c-2741-4c10-a11d-8266bcc1297d" />
  <p align="center">
  <font size=5><strong>Unlearning’s Blind Spots: Over‑Unlearning and Prototypical Relearning Attack</strong></font>
    <br>
      <a href="https://seung-b.github.io" target='_blank'>SeungBum Ha</a>,&nbsp;
      <a href="https://srompark.github.io/" target='_blank'>Saerom Park</a>,&nbsp;
      <a href="https://sites.google.com/view/swyoon89" target='_blank'>Sung Whan Yoon</a>
    <br>
  Graduate School of Artificial Intelligence, Ulsan National Institute of Science & Technology
  </p>
</p>

## News
- **2026/05:** 🎉 Our paper *"Unlearning’s Blind Spots: Over-Unlearning and Prototypical Relearning Attack"* was accepted to **ICML 2026**.
- **2025/06:** arXiv version released.


## Abstract
Machine unlearning (MU) aims to expunge a designated forget set from a trained model without costly retraining, yet the existing techniques overlook two critical blind spots: “over‑unlearning’’ that deteriorates retained data near the forget set, and post‑hoc “relearning” attacks that aim to resurrect the forgotten knowledge.
We first derive the over-unlearning metric $\text{OU}@\varepsilon$, which represents the collateral damage to the nearby region of the forget set, where the over-unlearning mainly appears.
Next, we expose an unforeseen relearning threat on MU, i.e., the Prototypical Relearning Attack, which exploits the per-class prototype of the forget class with just a few samples, and easily restores the pre-unlearning performance.
To counter both blind spots, we introduce $\texttt{Spotter}$, a plug‑and‑play objective that combines (i) a masked knowledge‑distillation penalty on the nearby region of forget set to suppress $\text{OU}@\varepsilon$, and (ii) an intra‑class dispersion loss that scatters forget-class embeddings, neutralizing prototypical relearning attacks.
On CIFAR-10, as one of validations, $\texttt{Spotter}$ reduces $\text{OU}@\varepsilon$ by below the $0.05\times$ of the baseline, drives forget accuracy to 0\%, preserves accuracy of the retain set within 1\% of difference with the original, and denies the prototype‑attack by keeping the forget set accuracy within <1\%, without accessing retained data.
It confirms that $\texttt{Spotter}$ is a practical remedy of the unlearning’s blind spots.

## Settings

The supplied trainer covers ResNet-18 on CIFAR-10. Run from the repository root with a CUDA-enabled PyTorch environment for the notebook's default device settings. CIFAR-10 downloads to `./data`.

```bash
git clone https://github.com/Seung-B/Spotter-Unlearning.git
cd Spotter-Unlearning
python -m pip install torch torchvision jupyterlab numpy tqdm umap-learn timm
jupyter lab
```

On the current checkout, remove the imports of the absent `boundary_unlearning` and `mia` modules from `agents/__init__.py` and remove `from agents.adv import FGSM` from the trainer notebook. The CIFAR-10 workflow uses the helpers in `ov_utils.py` and `proto_utils.py`.

## Class-level unlearning setup

Spotter addresses **class-level unlearning**. Given a pretrained classifier $f_\theta$ and forget-class labels $C_f$, the goal is to obtain $f_{\theta_u}$ with low accuracy on those classes and high accuracy on the remaining classes. The forget set $D_f$ contains the training examples labeled by $C_f$. Spotter updates the model using $D_f$ and perturbations generated from $D_f$. The notebook also loads retained data to evaluate accuracy and prepares a separate retain-only retraining baseline.

## Over-Unlearning Metric ($\mathrm{OU}@\varepsilon$)

Overall retain accuracy can hide changes near the forget-class boundary. The paper probes this region with perturbed forget examples $A_\varepsilon(D_f)=\lbrace x+\delta : x\in D_f,\ \delta\in\Delta_\varepsilon(x;\theta)\rbrace$ (Eq. 1). Let $p_\theta(x)=\mathrm{softmax}(z_\theta(x))$ and $m_c=\mathbf{1}[c\notin C_f]$. The masked teacher distribution (Eq. 2) is

$$
q_\theta(x)=\frac{m\odot p_\theta(x)}{\sum_c m_c\,p_{\theta,c}(x)}.
$$

Masking removes probability mass from the forget classes while preserving the relative probabilities of the retained classes. The metric compares this target with the unlearned model's full probability vector (Eq. 3):

$$
\mathrm{OU}@\varepsilon =
\frac{1}{|A_\varepsilon(D_f)|}
\sum_{x'\in A_\varepsilon(D_f)}
D\!\left(q_\theta(x'),p_{\theta_u}(x')\right).
$$

| Paper | Implementation |
| --- | --- |
| Eq. (1), perturbed set | [`ov_utils.py`](ov_utils.py#L134) → `create_adversarial_loader_pgd_multi` for PGD and [`create_adversarial_loader_gaussian`](ov_utils.py#L197) for Gaussian noise. Both are called in **Perturbed Set Generation** in [`Spotter.ipynb`](Spotter.ipynb). |
| Eq. (2), masked softmax | [`ov_utils.py`](ov_utils.py#L30) → `mask_full_target_soft` takes teacher probabilities, zeros every forget-class column, and renormalizes each row. |
| Eq. (3), mean divergence | [`ov_utils.py`](ov_utils.py#L95) → `compute_divergence_adjusted` computes JS against the unmasked student output and averages over samples. [`compare_unlearning_methods`](ov_utils.py#L127) calls it once per model. |

Lower values indicate closer agreement on the perturbed inputs. The notebook uses Jensen–Shannon divergence for evaluation and reports scores separately for PGD and Gaussian perturbations. Use the same original model and perturbation set when comparing methods. See [ov_utils.py](ov_utils.py) and [paper §3.1](https://arxiv.org/pdf/2506.01318#page=3).

## Prototypical Relearning Attack (PRA)

PRA tests whether an unlearned model still encodes enough class structure for a few labeled examples to restore a forget class. For class $c$, average the unlearned model's penultimate features over $k$ labeled support examples (Eq. 4):

$$
p_c=\frac{1}{k}\sum_{i=1}^{k}\phi_{\theta_u}(x_i^{(c)}).
$$

In the notebook's cosine setting, $(\hat w_c,\hat b_c)=(p_c/\|p_c\|_2,0)$. For squared Euclidean scoring, the paper derives $(\hat w_c,\hat b_c)=(2p_c,-\|p_c\|_2^2)$ (Eqs. 5–6). PRA mixes the prototype parameters into the forget-class rows of the linear head (Eq. 7):

$$
(w_c^\star,b_c^\star)=(1-\alpha)(w_c^{(u)},b_c^{(u)})+\alpha(\hat w_c,\hat b_c),
\qquad c\in C_f.
$$

| Paper | Implementation |
| --- | --- |
| Eq. (4), prototype mean | [`proto_utils.py`](proto_utils.py#L27) → `update_fc_with_prototypes` collects pooled embeddings and computes `torch.stack(flist, dim=0).mean(dim=0)` for each forget class. [`create_attack_loaders`](proto_utils.py#L84) supplies the support loader. |
| Eqs. (5)–(6), prototype scores | In `update_fc_with_prototypes`, the `metric='cosine'` branch uses the normalized prototype and zero bias. For the paper's squared Euclidean formula with the raw prototype, use `metric='l2', normalize_proto=False`. |
| Eq. (7), head interpolation | In the same function, `w_new` and `b_new` mix prototype and original head parameters using `alpha`, then write the forget-class rows to `model.fc`. |

The backbone and retain-class rows stay fixed. The demo uses five support examples per forget class. Report both forget and retain accuracy after PRA. Lower post-PRA forget accuracy indicates stronger resistance at comparable retained utility. Use the same support split and report $\alpha$ for each model. In the demo, the support examples come from the training split and can overlap the examples used for post-PRA evaluation. Use a disjoint query set for a held-out attack evaluation. The helper modifies its input model in place, so pass a deep copy when preserving the pre-attack model. See [proto_utils.py](proto_utils.py) and [paper §3.2](https://arxiv.org/pdf/2506.01318#page=4).

## Spotter objective

Spotter initializes the student from the original model and uses that original model as a fixed teacher. Define $L_{\mathrm{KD}}(S)$ as the mean masked distillation loss over an input set $S$. The clean term suppresses forget-class outputs on $D_f$, while the perturbed term encourages the student to preserve the teacher's relative retain-class scores near $D_f$ (Eqs. 8–9):

$$
L_{\mathrm{KD}}(S)=\frac{1}{|S|}\sum_{x\in S}D_{\mathrm{KL}}\!\left(q_\theta(x)\,\|\,p_{\theta_u}(x)\right),
\qquad L_u=L_{\mathrm{KD}}(D_f),\quad L_o=L_{\mathrm{KD}}(A_\varepsilon(D_f)).
$$

To weaken the class prototypes exploited by PRA, Spotter minimizes the cosine similarity between distinct embeddings from the same forget class. With $n_c=|D_f^{(c)}|$ and $h_i=\phi_{\theta_u}(x_i)$, the paper averages the pairwise similarity within each class, then averages over classes (Eq. 10):

$$
L_{\mathrm{sim}}=\frac{1}{|C_f|}\sum_{c\in C_f}
\frac{1}{n_c(n_c-1)}\sum_{\substack{1\le i,j\le n_c\\i\ne j}}\cos(h_i,h_j).
$$

The notebook pools all distinct same-class pairs within each minibatch. This gives more weight to classes with more pairs when several classes share a batch. It returns zero for a batch with no valid pairs. The total loss (Eq. 11) is

$$
L=\lambda_1 L_u+(1-\lambda_1)L_o+\lambda_2 L_{\mathrm{sim}}.
$$

| Paper | Implementation |
| --- | --- |
| Eqs. (8)–(9), masked distillation | In [`Spotter.ipynb`](Spotter.ipynb) → **Spotter** → training cell, `loss_unlearn` and `adv_loss_unlearn` are the `F.kl_div` calls on clean and PGD-perturbed forget batches, respectively. Both targets come from `mask_full_target_soft`. |
| Eq. (10), intra-class dispersion | [`ov_utils.py`](ov_utils.py#L39) → `get_features` extracts pooled embeddings, and [`dispersion_loss`](ov_utils.py#L51) computes their mean same-class cosine similarity. The training cell stores the result in `loss_disp`. |
| Eq. (11), total loss | In the **Spotter** training cell, `loss = lambda_1 * loss_unlearn + (1 - lambda_1) * adv_loss_unlearn + lambda_2 * loss_disp` is the value sent to `loss.backward()`. |

See [Spotter.ipynb](Spotter.ipynb) and [paper §4](https://arxiv.org/pdf/2506.01318#page=5).

## Run the CIFAR-10 example

1. Open [ResNet18_CIFAR10_Trainer.ipynb](ResNet18_CIFAR10_Trainer.ipynb). Run **Base Trainer** to train on all classes and produce `checkpoints_cifar10/resnet18_cifar10_best.pth`. In **Exclude Trainer**, set `excluded_classes = [0]` to match the demo, then run that section to create `checkpoints_cifar10/resnet18_cifar10_retrain_best.pth`. The latter is the retain-only reference for the optional **Retrain-Eval** section. Run **Base Trainer** again or reload the full dataset before changing the excluded class in the same kernel because **Exclude Trainer** replaces `trainset` with a subset.
2. Open [Spotter.ipynb](Spotter.ipynb) and run **Setup** and **Perturbed Set Generation**. Set `unlearn_classes` to the labels you intend to forget. To run the optional **Original-Eval** PRA check, pass `deepcopy(model)` to `update_fc_with_prototypes` so the original classifier remains intact for distillation and OU evaluation. Skip **Retrain-Eval** if you did not generate the retain-only checkpoint.
3. Run **Spotter**. The demo uses batch size 128, 10 epochs of SGD with learning rate `1e-4`, $\lambda_1=0.7$, and $\lambda_2=1$. It writes `checkpoints_cifar10/resnet18_cifar10_Spotter.pth`, then reloads the checkpoint to report train/test forget and retain accuracy, the two OU scores, and post-PRA accuracy.
4. Read the metrics together. Low forget accuracy measures suppression of the requested classes, high retain accuracy measures preserved utility, and low OU measures agreement with the masked teacher in the forget neighborhood. Compare pre- and post-PRA accuracy to quantify how much the prototype update restores.

The demo passes PGD `epsilon=0.03`, `step_size=0.01` and `num_steps=3`, and uses Gaussian `noise_std=0.01`. Both helpers clip to `[0, 1]`, while the supplied loaders already apply channel normalization. For a pixel-space perturbation budget, generate and clip perturbations on raw `[0, 1]` tensors and apply the model's channel normalization at its input. The notebook includes a CIFAR-100 loading option, which requires matching checkpoints that the supplied CIFAR-10 trainer does not produce.

## Citation
```
@InProceedings{pmlr-v306-ha26b,
  title = 	 {Unlearning’s Blind Spots: {O}ver-{U}nlearning and Prototypical Relearning Attack},
  author =       {Ha, Seungbum and Park, Saerom and Yoon, Sung Whan},
  booktitle = 	 {Proceedings of the 43rd International Conference on Machine Learning},
  pages = 	 {39108--39126},
  year = 	 {2026},
  editor = 	 {Zhang, Tong and Dudik, Miroslav and Jaggi, Martin and Agarwal, Alekh and Li, Sharon and Schuurmans, Dale and Zhu, Jerry and Berkenkamp, Felix and Dong, Hanze and Bietti, Alberto},
  volume = 	 {306},
  series = 	 {Proceedings of Machine Learning Research},
  month = 	 {06--11 Jul},
  publisher =    {PMLR},
  pdf = 	 {https://raw.githubusercontent.com/mlresearch/v306/main/assets/ha26b/ha26b.pdf},
  url = 	 {https://proceedings.mlr.press/v306/ha26b.html}
}
```
