# Multi-step-Koopman
[![Website](https://img.shields.io/badge/Website-SOLARIS-002d72.svg)](https://solaris-jhu.github.io/Multi-step-Koopman/)
[![arXiv](https://img.shields.io/badge/arXiv-2601.11901-b31b1b.svg)](https://arxiv.org/abs/2601.11901)

MPC is widely used in real-time applications, but practical implementations are typically restricted to convex QP formulations to ensure fast and certified execution.  A common workaround is to approximate nonlinear dynamics via online linearization, yielding a sequence of QPs. These methods are often referred to as model-based approximation approaches.

Recently, data-driven approximation approaches via the Koopman Operator have emerged as computationally efficient ways to handle nonlinear systems in QP-based MPC. In contrast to localized linearization methods, Koopman-MPC approaches aim to construct a globally valid linear predictor in the lifted observable space. This distinction is also reflected in the resulting control laws: linearization-based MPC yields a QP parameterized directly by the current state $x(t)$, i.e.,  $u(t)=\mathrm{QP}(x(t))$, whereas Koopman-MPC yields a QP parameterized in a high-dimensional observable space via a nonlinear lifting map $\phi(\cdot)$, i.e., $u(t)=\mathrm{QP}(\phi(x(t))$. This richer parameterization explains the improved closed-loop performance often observed in Koopman-MPC 

Extended Dynamic Mode Decomposition (EDMD), a representative Koopman approach, fixes a dictionary of observables $\phi(\cdots)$ and identifies the linear state-space matrices $\{A,B,C\}$ via convex least-squares. While EDMD is computationally scalable and analytically tractable, its performance is limited by the expressiveness and selection of the observable dictionary. Deep neural network (DNN) based representations of the observables and the linear state-space matrices $\{A,B,C\}$ can be jointly identified through a nonconvex learning problem. Within the DNN framework, the training objective can naturally be extended to a multi-step prediction loss. Notably, minimizing this loss promotes high-fidelity multi-step prediction, which is essential in finite-horizon MPC.

Extending existing EDMD approaches to a multi-step prediction minimization setting necessitates terms of the form $\{A^k,\cdots,A\}$, which breaks the convexity of the original least-squares problem and results in a nonconvex optimization formulation; For example,

$$
\min_{A,B}\sum_{j=1}^{M_m}\sum_{k=1}^{H}
\left\Vert
\psi(x_{j,k})-A^k\psi(x_{j,0})
-\sum_{m=0}^{k-1}A^{k-1-m}Bu_{j,m}
\right\Vert_2^2
$$

where $H$ is the prediction horizon and $M_m$ is the number of sampled trajectories:

$$
\mathcal{D}= \{(x_{j,0},\,x_{j,k},\,u_{j,0:(k-1)}), j\in\{1,\dots,M_m\},\ k\in\{1,\dots,H\}\}.
$$

($x_{j,k}$ and $u_{j,k}$ denote the state and control input at the $k$ -th sampling time of the $j$ -th trajectory). 
Moreover, condensing a Koopman-MPC problem into a QP ultimately requires the multi-step state-control mapping: $$(x_{1},\cdots,x_{H})=\mathbf{E}\phi(x(t))+\mathbf{F}(u_0,\cdots,u_{H-1})$$
which is obtained by recursively propagating the lifted linear dynamics defined by $\{A,B,C\}$ over the horizon $H$, where the matrices $\{\mathbf{E},\mathbf{F}\}$ are constructed from $\{A,B,C\}$ accordingly.  

## Method: ($\ell_1$-regularized) least-square multi-step EDMD
### (1)
Motivated by this observation, this paper proposes a multi-step EDMD algorithm that directly learns the matrices $\{\mathbf{E},\mathbf{F}\}$ governing the multi-step state-control mapping, thereby bypassing the identification of $\{A,B,C\}$ and the subsequent construction of $\{\mathbf{E},\mathbf{F}\}$ used in conventional Koopman-MPC approaches. As a result, our algorithm admits a convex least-squares formulation. Our proposed multi-step EDMD approach directly learns the matrices $\mathbf{E}$ and $\mathbf{F}$ from the data $\mathcal{D}$ via solving the multi-step prediction error minimization problem:

$$
\min_{\mathbf{E},\mathbf{F}} \sum_{j=1}^{M_m} \bigg\lVert X_j -  \mathbf{E} \psi(x_{j,0}) - \mathbf{F} U_{j}\bigg\rVert_2^2  
$$

where $X_j = \mathrm{vec}[x_{j,1},x_{j,2}, \cdots{}, x_{j,H}]$ and $U_j = \mathrm{vec}[u_{j,0},u_{j,1},\cdots{}, u_{j,H-1}]$ are trajectory samples from the data set $\mathcal{D}$. This reformulated problem is now a least-squares optimization that is convex and further parallelizable.  

We show that the proposed multi-step EDMD identification problem can be decomposed at a prediction horizon level and state coordinates level, enabling parallelized identification of $\{\mathbf{E},\mathbf{F}\}$ and facilitating the incorporation of row-wise $\ell_1$ regularization on $\mathbf{E}$ for dictionary pruning. Dictionary pruning mitigates the difficulty of dictionary selection by automatically removing functions that are irrelevant to the system dynamics. Consequently, we obtain a least-squares-based multi-step EDMD algorithm with parallelization and integrated dictionary pruning.

<img width="458" alt="Algorithm 1: Elastic-net-regularized multi-step EDMD with pruning of nonlinear observables" src="assets/algorithm1_elastic_net_ms_edmd_pruning.png" />


### (2)
Furthermore, we provide a non-asymptotic analysis of both one-step and multi-step EDMD under finite data regimes. For one-step EDMD, we show that model errors compound through repeated composition, potentially leading to error growth that is exponential in the prediction horizon. In contrast, the proposed multi-step EDMD yields error bounds that depend only on the target multi-step mapping, rather than on the accuracy of intermediate EDMD approximations. This distinction provides a principled explanation for the improved long-horizon prediction performance observed with the proposed multi-step EDMD approach.

## Citation

If you use multi-step Koopman EDMD in your research, please cite:

```bibtex
@misc{wu2026least_squares_multistep_koopman,
  title = {Least-Squares Multi-Step Koopman Operator Learning for Model Predictive Control},
  author = {Liang Wu and Wallace Gian Yion Tan and Leqi Zhou and Richard D. Braatz and Jan Drgona},
  year = {2026},
  eprint = {2601.11901},
  archivePrefix = {arXiv},
  primaryClass = {eess.SY},
  doi = {10.48550/arXiv.2601.11901},
  url = {https://arxiv.org/abs/2601.11901}
}
```
