\documentclass[10pt,aspectratio=169]{beamer}
\usetheme{Madrid}
\usecolortheme{default}
\definecolor{navy}{RGB}{26,53,88}
\definecolor{accent}{RGB}{19,114,127}
\setbeamercolor{structure}{fg=navy}
\setbeamercolor{block title}{bg=navy,fg=white}
\setbeamercolor{block body}{bg=navy!5}
\setbeamertemplate{navigation symbols}{}
\setbeamertemplate{footline}[frame number]
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb,bm,booktabs,graphicx,array,tabularx}
\usepackage{tikz}
\usepackage{makecell}
\usetikzlibrary{arrows.meta,positioning}
\graphicspath{{../figures/}}
\newcommand{\gain}[1]{\textcolor{accent}{\textbf{#1}}}
\newcommand{\notefoot}[1]{\vfill{\scriptsize\color{gray}#1}}
\newcommand{\tbd}{\textcolor{red!70!black}{\textit{TBD}}}
\newcommand{\figph}[2]{\fcolorbox{gray}{gray!8}{\parbox[c][#2][c]{#1}{\centering\color{gray}\small Severity figure\\to be added}}}
% roadmap with optional highlight (0 = none)
\newcommand{\rmitem}[4]{\ifnum#1=0 \item \textbf{#3} \hfill #4\else\ifnum#1=#2 \item \textbf{\textcolor{accent}{#3}} \hfill \textcolor{accent}{#4}\else\item \textcolor{gray}{#3} \hfill \textcolor{gray}{#4}\fi\fi}
\newcommand{\roadmap}[1]{%
\large
\begin{enumerate}\setlength\itemsep{9pt}
\rmitem{#1}{1}{Background, Objective and Data}{6 min}
\rmitem{#1}{2}{Literature Review and Research Questions}{3 min}
\rmitem{#1}{3}{Shared Methodology}{6 min}
\rmitem{#1}{4}{Part A: Claim Frequency -- Methods and Results}{7 min}
\rmitem{#1}{5}{Part B: Claim Severity -- Methods and Results}{5 min}
\rmitem{#1}{6}{Discussion and Conclusion}{3 min}
\end{enumerate}}
\title[Insurance DL and Binning]{The Impact of Data-Driven Binning on Deep Learning Models for Automobile Insurance Claim Frequency and Severity Prediction}
\subtitle{An Empirical Comparison of GLM, GAM, FFNN and CANN}
\author{Group Members: [Names]}
\institute{Deep Learning Final Project}
\date{December 15, 2026}
\begin{document}
% 1
\begin{frame}[plain]\titlepage\end{frame}
% 2
\begin{frame}{Presentation Roadmap}
\roadmap{0}
\end{frame}
%%%%%%%%%%%%%%%%%%%% 1. Background, objective, data
\begin{frame}{Background: Technical Pricing of Insurance Contracts}
\small
\begin{columns}[T,onlytextwidth]
\column{.50\textwidth}
\textbf{The pricing problem}
\begin{itemize}\setlength\itemsep{6pt}
\item Premium is fixed at underwriting; true cost is known only after claims are settled.
\item \textbf{Technical premium} = expected loss on a contract.
\item P\&C practice: model claim \textbf{frequency} and \textbf{severity} separately, as functions of policy and policyholder features.
\end{itemize}
\column{.47\textwidth}
\begin{block}{Frequency--severity decomposition}
$F_i$: claims per unit of exposure\\
$S_i$: average cost per claim\\[-2pt]
\[\boxed{\pi_i=\mathbb E(F_i)\times\mathbb E(S_i)}\]
\vspace{-4pt}{\scriptsize (assuming $F_i$ and $S_i$ independent)}\\[3pt]
Expected loss for exposure $e_i$: \;$e_i\times\pi_i$
\end{block}
\end{columns}
\vspace{10pt}
\begin{alertblock}{Industry practice}
Categorical tariff classes are easy to interpret and adjust $\Rightarrow$ insurers \textbf{bin all risk factors} for the GLM.
\end{alertblock}
\notefoot{This study models both components: claim frequency and claim severity.}
\end{frame}
\begin{frame}{Research Objective}
Test whether actuarial data-driven binning helps both \textbf{classical models} and \textbf{deep neural networks} on the \emph{same} motor insurance dataset.\par
\vspace{8pt}
\begin{columns}[T,onlytextwidth]
\column{.48\textwidth}
\begin{block}{Raw continuous input}
\begin{itemize}
\item Keep exact numerical values (e.g., driver age 24 vs. 29).
\item Standardize numerical features for neural nets.
\item GLM uses linear effects unless transformed.
\end{itemize}
\end{block}
\column{.48\textwidth}
\begin{block}{Data-driven binning}
\begin{itemize}
\item Learn cut points from fitted GAM smooth effects.
\item Represent each interval as a category.
\item Allows stepwise effects but loses within-bin detail.
\end{itemize}
\end{block}
\end{columns}
\vspace{9pt}\begin{alertblock}{Central trade-off}
\textbf{More flexible representation for GLM} vs. \textbf{possible information loss for neural networks}.
\end{alertblock}
\end{frame}
\begin{frame}{Dataset and Data Preparation (CASdatasets 1.2-1)}
\small
\begin{columns}[T,onlytextwidth]
\column{.48\textwidth}
\textbf{677,991 policy records}
\begin{itemize}\setlength\itemsep{5pt}
\item Response: \texttt{ClaimNb} (count of claims)
\item Exposure: \texttt{Exposure} (policy duration)
\item Numeric: \texttt{VehPower}, \texttt{VehAge}, \texttt{DrivAge}, \texttt{BonusMalus}, \texttt{LogDensity}
\item Categorical: \texttt{VehBrand}, \texttt{VehGas}, \texttt{Area}, \texttt{Region}
\end{itemize}
\column{.49\textwidth}
\textbf{Data preparation}\\[4pt]
\textit{Both}: Density transformed as $\log(\texttt{Density})$.\\[4pt]
\textit{Frequency} (\texttt{freMTPL2freq})
\begin{itemize}
\item \texttt{ClaimNb} clipped at 4 (8 records).
\item \texttt{Exposure} clipped at 1.0 (1,224 records).
\end{itemize}
\textit{Severity} (\texttt{freMTPL2sev})
\begin{itemize}
\item All 26,444 claims on 24,944 policies kept; \texttt{ClaimNb} not clipped.
\item \texttt{ClaimAmount} capped at training 99.5\% quantile (EUR 29,444; 153 claims); loading factor 1.38 (uncapped / capped training total).
\item Response: mean capped amount per policy, weight $N_i$.
\end{itemize}
\end{columns}
\notefoot{No nonpositive exposure, density or claim amount in the supplied data. The reported clipping and capping choices may affect the estimand; results are specific to these preprocessing decisions.}
\end{frame}
\begin{frame}{Data Integrity and Train/Validation/Test Split}
\begin{columns}[T,onlytextwidth]
\column{.5\textwidth}
\textbf{Experimental safeguards}
\begin{itemize}\setlength\itemsep{7pt}
\item One policy-level 70/15/15 train/validation/test split, shared by frequency and severity.
\item Stratified by $\mathbf{1}(N_i>0)$.
\item Scale / encode / estimate GAM / find bins / set the severity cap \textbf{on training data only}.
\item Apply the fitted transformations unchanged to validation and test data.
\end{itemize}
\column{.45\textwidth}
\textbf{Observed split statistics}\\[3pt]
\begin{tabular}{lrr}\toprule
&Policies&Claims\\\midrule
Train&474,593&18,495\\
Validation&101,699&3,942\\
Test&101,699&3,968\\\bottomrule
\end{tabular}\par
\vspace{8pt}\textbf{Claim occurrence rate:} approx. 3.68\% of policies had at least one claim (stratified splitting).
\end{columns}
\notefoot{Policy and claim counts refer to the cleaned, clipped frequency data (\texttt{ClaimNb} $\le 4$, \texttt{Exposure} $\le 1$).}
\end{frame}
%%%%%%%%%%%%%%%%%%%% 2. Literature and RQs
\begin{frame}{Literature Review: Three Complementary Papers}
\small
\renewcommand{\arraystretch}{1.35}
\begin{tabularx}{\linewidth}{p{.22\linewidth}X p{.24\linewidth}}\toprule
\textbf{Reference}&\textbf{Main contribution}&\textbf{Our use}\\\midrule
Henckaerts et al. (2018)&Data-driven construction of insurance tariff classes using GAM effects and binning methods&GAM $\rightarrow$ evolutionary-tree bins\\
Holvoet et al. (2025)&Insurance pricing benchmark across classical and neural methods including CANN&GLM / FFNN / CANN comparison\\
Gorishniy et al. (2022)&Numerical feature embeddings for tabular deep learning&Motivation for PLE; \emph{future work only}\\\bottomrule
\end{tabularx}
\vspace{10pt}\begin{block}{Research contribution}\textbf{Reproduction + extension}: compare \emph{the same learned bins} across classical and deep models using a common split and common metrics.\end{block}
\end{frame}
\begin{frame}{Research Questions and Testable Expectations}
\begin{enumerate}\setlength\itemsep{9pt}
\item \textbf{RQ1 -- Classical model:} Does GAM-based binning improve GLM compared with raw linear effects?\\ {\small Expectation: bin indicators may capture nonlinear risk differences.}
\item \textbf{RQ2 -- Deep learning:} Does binning also help FFNN and CANN?\\ {\small Competing mechanisms: better grouping vs. loss of within-bin information.}
\item \textbf{RQ3 -- Calibration:} Is lower deviance associated with A/E closer to one?\\ {\small Evaluate predictive loss and aggregate calibration separately.}
\item \textbf{RQ4 -- Frequency vs.\ severity:} Does the effect of binning differ between the two components?\\ {\small RQ1--RQ3 are answered separately in Part A (frequency) and Part B (severity).}
\end{enumerate}
\notefoot{Neural-network results are means over 10 seeds; significance is assessed with Diebold--Mariano tests on test policies.}
\end{frame}
%%%%%%%%%%%%%%%%%%%% 3. Shared methodology
\begin{frame}{Roadmap}
\roadmap{3}
\end{frame}
\begin{frame}{Shared Pipeline for Both Parts}
\centering
\begin{tikzpicture}[
  box/.style={draw=navy,fill=navy!6,rounded corners=3pt,align=center,font=\small,text width=2.25cm,minimum height=1.05cm},
  outbox/.style={draw=accent,fill=accent!10,rounded corners=3pt,align=center,font=\small,text width=2.25cm,minimum height=1.05cm},
  arr/.style={-{Stealth[length=2.2mm]},thick,navy!70}]
\node[box] (data) at (0,0) {Training data\\\footnotesize(freq or sev)};
\node[box] (gam) at (3.0,-1.1) {GAM\\\footnotesize Poisson / Gamma};
\node[box] (tree) at (6.0,-1.1) {Weighted\\evtree cuts};
\node[box] (bin) at (9.0,-1.1) {Binned\\features};
\node[box] (raw) at (9.0,1.1) {Raw\\features};
\node[outbox] (mod) at (12.0,0) {GLM, FFNN,\\CANN};
\draw[arr] (data.south) |- (gam.west);
\draw[arr] (data.north) |- (raw.west);
\draw[arr] (gam) -- (tree);
\draw[arr] (tree) -- (bin);
\draw[arr] (raw.east) -| (mod.north);
\draw[arr] (bin.east) -| (mod.south);
\end{tikzpicture}
\vspace{12pt}

\small
\begin{tabular}{p{.3\linewidth}p{.3\linewidth}p{.3\linewidth}}\toprule
&\textbf{Part A: Frequency}&\textbf{Part B: Severity}\\\midrule
Target&Claim count $N_i$&Mean claim amount $Y_i$\\
Distribution / link&Poisson, log&Gamma, log\\
Offset / weight&$\log e_i$ offset&Weight $N_i$\\
Policies used&All policies&Policies with $N_i>0$\\\bottomrule
\end{tabular}
\notefoot{Same 70/15/15 policy-level split, model classes, NN configuration and metrics design in both parts.}
\end{frame}
\begin{frame}{Classical Benchmarks: GLM vs. GAM}
\small
\begin{block}{GLM with log link (raw or binned)}
\[\eta_{\rm GLM}(x)=\beta_0+\bm\beta^\top x,\qquad \text{Poisson (Part A) or Gamma (Part B)}\]
Raw: standardized numerical predictors + categorical dummy variables.\\
Binned: tariff-class dummies + the same categorical risk factors.
\end{block}
\begin{block}{Generalized additive model (GAM)}
\[\eta_{\rm GAM}(x)=\beta_0+\sum_{j=1}^{5}f_j(x_j)+\bm\gamma^\top z\]
Smooth $f_j$ terms learn nonlinear effects; \texttt{mgcv::bam} with log link: Poisson with $\log(e_i)$ offset (A), Gamma with weights $N_i$ (B).
\end{block}
\notefoot{GAM is a flexible statistical baseline; it is not a guaranteed upper bound on performance.}
\end{frame}
\begin{frame}{From GAM Smooth Effects to Binned Variables}
\begin{columns}[c,onlytextwidth]
\column{.56\textwidth}
\centering\includegraphics[width=\linewidth,height=.70\textheight,keepaspectratio]{gam_smooth.png}
\column{.41\textwidth}
\small
\textbf{Procedure (training set only)}
\begin{enumerate}\setlength\itemsep{8pt}
\item Fit a GAM \emph{separately} for each part: Poisson (frequency), Gamma (severity).
\item Extract $\hat f_j(x)$ for unique numerical values.
\item Weight each value by its policy count.
\item Find the optimal depth-3 tree per variable (evtree criterion).
\item Convert terminal nodes to bin categories.
\end{enumerate}
\end{columns}
\notefoot{Figure: frequency GAM (training data); the Appendix shows the severity GAM. x-axes show the central 99.5\% of training policies.}
\end{frame}
\begin{frame}{Binning Design and Interpretation}
\small
\begin{columns}[T,onlytextwidth]
\column{.5\textwidth}
\textbf{Five numerical features binned}
\begin{itemize}\setlength\itemsep{7pt}
\item \texttt{VehPower}, \texttt{VehAge}, \texttt{DrivAge}
\item \texttt{BonusMalus}, \texttt{LogDensity}
\item Weighted depth-3 tree approximation to each GAM term
\item Maximum tree depth = 3
\item 8 categories per variable in both parts
\end{itemize}
\column{.47\textwidth}
\begin{alertblock}{Key caution}
The bin count is a complexity \emph{cap outcome}, not evidence that it is optimal. Node identifiers are \emph{categories}, not ordered risk scores.
\end{alertblock}
\begin{block}{Evaluation fairness}
Frequency and severity each use their own GAM cuts, applied unchanged to \textbf{train/val/test}.
\end{block}
\end{columns}
\end{frame}
\begin{frame}{Neural Architecture 1: Feedforward Neural Network}
\begin{columns}[T,onlytextwidth]
\column{.54\textwidth}
\begin{block}{FFNN predictor}
\[h_1=\operatorname{ReLU}(W_1x+b_1)\]
\[h_2=\operatorname{ReLU}(W_2h_1+b_2)\]
\[\boxed{\hat\eta_i=W_3h_2+b_3}\]
\small Part A: $\hat\mu_i=e_i\exp(\hat\eta_i)$\quad Part B: $\hat\mu_i=\exp(\hat\eta_i)$
\end{block}
\column{.43\textwidth}
\textbf{Architecture}
\begin{center}\fbox{Input: Raw / Binned}\\[9pt]$\downarrow$\\[5pt]\fbox{Dense 64 + ReLU}\\[9pt]$\downarrow$\\[5pt]\fbox{Dense 32 + ReLU}\\[9pt]$\downarrow$\\[5pt]\fbox{1 log-mean output}\end{center}
\end{columns}
\notefoot{For both feature types and both parts, network depth and optimizer settings were held fixed.}
\end{frame}
\begin{frame}{Neural Architecture 2: Combined Actuarial NN}
\begin{block}{CANN: classical baseline plus NN correction}
\[\boxed{\hat\eta_{\rm CANN}(x)=\hat\eta_{\rm GLM}(x)+f_\theta(x)}\]
\[\hat\mu_i=\hat\mu_{\rm GLM}(x_i)\exp\{f_\theta(x_i)\}\]
\end{block}
\vspace{5pt}
\begin{columns}[T,onlytextwidth]
\column{.49\textwidth}
\textbf{Raw CANN}
\begin{itemize}\item Fixed GLM-Raw baseline\item NN receives Raw features\end{itemize}
\column{.49\textwidth}
\textbf{Binned CANN}
\begin{itemize}\item Fixed GLM-Binned baseline\item NN receives Binned features\end{itemize}
\end{columns}
\vspace{5pt}\small \textbf{Zero-initialized output layer:} at epoch 0, CANN equals its fitted GLM (Poisson GLM in Part A, Gamma GLM in Part B); training learns a multiplicative adjustment.
\end{frame}
\begin{frame}{Training Protocol and Loss Function}
\small
\begin{columns}[T,onlytextwidth]
\column{.45\textwidth}
\textbf{Fixed NN configuration}
\begin{tabular}{ll}\toprule
Hidden widths&(64, 32)\\
Activation&ReLU\\
Optimizer&Adam\\
Learning rate&$10^{-3}$\\
Batch size&10,000\\
Max epochs&200\\
Early stopping&15 epochs\\
Random seeds&1--10\\
Output init&FFNN: mean; CANN: 0\\\bottomrule
\end{tabular}
\column{.52\textwidth}
\textbf{Loss = negative log-likelihood of each part}
\begin{itemize}
\item Part A: Poisson (with exposure offset).
\item Part B: Gamma, weighted by $N_i$.
\item Early stop on validation deviance.
\item Restore the best validation weights.
\item Compare on the same held-out test policies.
\end{itemize}
\end{columns}
\notefoot{Each NN is trained once per seed (initialisation and batch order); we report the mean (SD) over seeds. Severity: 17,461 training policies, i.e.\ 2 mini-batches per epoch.}
\end{frame}
%%%%%%%%%%%%%%%%%%%% 4. Part A: frequency
\begin{frame}{Roadmap}
\roadmap{4}
\end{frame}
\begin{frame}{Part A Problem: Predicting Insurance Claim Frequency}
\begin{columns}[T,onlytextwidth]
\column{.51\textwidth}
\textbf{Why does claim frequency matter?}
\begin{itemize}\setlength\itemsep{7pt}
\item A key input to risk-based auto insurance pricing.
\item Many policies report zero claims; positive counts are relatively rare.
\item Policies have different observed durations (\textit{exposure}).
\item Risk factors may affect claims nonlinearly.
\end{itemize}
\column{.46\textwidth}
\begin{block}{Target}
\[N_i=\text{Claim count for policy }i\]
\[e_i=\text{Exposure in policy-years}\]
\[\lambda_i=\text{Expected claims per exposure-year}\]
\[\boxed{\mathbb E[N_i\mid x_i]=e_i\lambda_i}\]
\end{block}
\end{columns}
\notefoot{Part A covers claim frequency (expected claim counts); Part B covers claim severity.}
\end{frame}
\begin{frame}{Part A Model: Poisson Frequency with Exposure Offset}
\begin{block}{Probabilistic framework}
\[N_i\mid x_i\sim\operatorname{Poisson}(e_i\lambda_i),\qquad \log\mu_i=\underbrace{\log e_i}_{\text{fixed offset}}+\underbrace{\eta(x_i)}_{\text{learned risk predictor}}\]
\end{block}
\vspace{4pt}\small
\begin{columns}[T,onlytextwidth]
\column{.5\textwidth}
\textbf{Why not just predict $N_i$ from features?}
\begin{itemize}\item A six-month policy has less exposure time than a full-year policy.
\item The exposure coefficient is fixed at 1 on the log scale.
\item Every model outputs a rate $\hat\lambda_i$, then predicts $\hat\mu_i=e_i\hat\lambda_i$.
\end{itemize}
\column{.46\textwidth}
\textbf{Training loss: Poisson NLL}
\[\mathcal L(\theta)=\frac1n\sum_i\big[\hat\mu_i-N_i\log\hat\mu_i\big]\]
\textit{Up to a term constant in model parameters.}
\end{columns}
\end{frame}
\begin{frame}{Part A Metrics: Poisson Deviance and A/E}
\small
\begin{block}{Mean Poisson deviance -- smaller is better}
\[D=\frac2n\sum_i\left[N_i\log\left(\frac{N_i}{\hat\mu_i}\right)-N_i+\hat\mu_i\right],\qquad 0\log(0/\hat\mu_i)=0.\]
\end{block}
\begin{block}{Actual / Expected (A/E) ratio -- closer to 1 is better}
\[\mathrm{A/E}=\frac{\sum_i N_i}{\sum_i\hat\mu_i}.\]
\end{block}
\small A/E $>1$: aggregate \textbf{underprediction}; A/E $<1$: aggregate \textbf{overprediction}. A/E close to 1 does not guarantee well-calibrated individual or risk-group predictions.
\notefoot{Significance: Diebold--Mariano test on per-policy deviance differences (NN losses averaged over seeds).}
\end{frame}
\begin{frame}{Part A Results: All Seven Models}
\small
\begin{columns}[c,onlytextwidth]
\column{.56\textwidth}
\centering\includegraphics[width=\linewidth]{raw_vs_binned.png}
\column{.42\textwidth}
\begin{tabular}{lr}\toprule Model & Test deviance\\\midrule
GLM-Raw&0.24119\\
GAM&0.23825\\
GLM-Binned&0.23801\\
FFNN-Raw&0.23845 {\scriptsize(0.00028)}\\
FFNN-Binned&0.23745 {\scriptsize(0.00032)}\\
CANN-Raw&0.23773 {\scriptsize(0.00016)}\\
\textbf{CANN-Binned}&\textbf{0.23702} {\scriptsize(0.00021)}\\\bottomrule
\end{tabular}\par
\vspace{6pt}\textbf{Best mean test deviance: CANN-Binned.}\\
{\scriptsize NN: mean (SD) over 10 seeds.}
\end{columns}
\notefoot{Intercept-only reference: 0.25213. FFNN-Raw is worse than GLM-Binned and GAM.}
\end{frame}
\begin{frame}{Part A Results: Within-Architecture Raw vs. Binned}
\small
\begin{tabularx}{\linewidth}{lrrrccX}\toprule
\textbf{Arch.}&\textbf{Raw dev.}&\textbf{Binned dev.}&\textbf{Change}&\textbf{Seeds better}&\textbf{DM $p$}&\textbf{Interpretation}\\\midrule
GLM&0.24119&\textbf{0.23801}&\gain{$-$1.32\%}&--&$<$0.001&Bins capture nonlinear effects.\\[6pt]
FFNN&0.23845&\textbf{0.23745}&\gain{$-$0.42\%}&10/10&0.001&Bins help the network too.\\[6pt]
CANN&0.23773&\textbf{0.23702}&\gain{$-$0.30\%}&10/10&0.026&Smaller but consistent gain.\\\bottomrule
\end{tabularx}
\vspace{12pt}
\begin{alertblock}{Main frequency finding}
\textbf{Binning improves all three architectures}; the gain is largest for the GLM and smaller for the neural networks.
\end{alertblock}
\notefoot{Change = (Binned $-$ Raw) / Raw. Seeds better: seeds in which Binned beats Raw. DM: two-sided Diebold--Mariano test on 101,699 test policies.}
\end{frame}
\begin{frame}{Part A Calibration: A/E Does Not Track Deviance}
\small
\begin{columns}[T,onlytextwidth]
\column{.55\textwidth}
\begin{tabular}{lrrc}\toprule
Model&Test dev.&A/E&A/E range (seeds)\\\midrule
GLM-Raw&0.24119&1.0030&--\\
GAM&0.23825&1.0022&--\\
GLM-Binned&0.23801&1.0015&--\\
FFNN-Raw&0.23845&1.0111&0.980--1.039\\
FFNN-Binned&0.23745&1.0122&0.984--1.044\\
CANN-Raw&0.23773&1.0174&0.991--1.040\\
\textbf{CANN-Binned}&\textbf{0.23702}&1.0112&0.981--1.040\\\bottomrule
\end{tabular}
\column{.42\textwidth}
\begin{alertblock}{Key observation}
The lowest-deviance model (CANN-Binned) is \emph{not} the best calibrated in aggregate. GLMs stay within 0.3\% of A/E $=1$; single NN runs can be off by up to 4.4\%.
\end{alertblock}
\small Deviance evaluates individual Poisson loss; A/E evaluates overall claim volume.
\end{columns}
\end{frame}
%%%%%%%%%%%%%%%%%%%% 5. Part B: severity
\begin{frame}{Roadmap}
\roadmap{5}
\end{frame}
\begin{frame}{Part B Problem and Model: Gamma Severity}
\small
\begin{columns}[T,onlytextwidth]
\column{.48\textwidth}
\textbf{Why model severity separately?}
\begin{itemize}\setlength\itemsep{6pt}
\item Defined only for policies with at least one claim ($N_i>0$).
\item Claim amounts are right-skewed and heavy-tailed.
\item Combined with frequency, gives the pure premium $\pi_i=\mathbb E(F_i)\times\mathbb E(S_i)$.
\end{itemize}
\vspace{4pt}
\textbf{Capping:} \texttt{ClaimAmount} capped at EUR 29,444 (training 99.5\% quantile); loading factor 1.38.
\column{.49\textwidth}
\begin{block}{Target and model}
$Y_i$: mean capped claim amount of policy $i$\\
$N_i$: number of claims (weight)
\[Y_i\mid x_i\sim\operatorname{Gamma},\quad \operatorname{Var}(Y_i\mid x_i)=\frac{\phi\,\mu_i^2}{N_i}\]
\[\log\mu_i=\eta(x_i)\quad\text{(no exposure offset)}\]
\end{block}
\textbf{Training loss: weighted Gamma NLL}
\[\mathcal L(\theta)=\frac1n\sum_i N_i\Big[\frac{Y_i}{\hat\mu_i}+\log\hat\mu_i\Big]\]
\end{columns}
\end{frame}
\begin{frame}{Part B Metrics: Gamma Deviance and A/E}
\small
\begin{block}{Mean weighted Gamma deviance -- smaller is better}
\[D=\frac2n\sum_i N_i\left[\frac{Y_i-\hat\mu_i}{\hat\mu_i}-\log\frac{Y_i}{\hat\mu_i}\right]\]
\end{block}
\begin{block}{Actual / Expected (A/E) ratio on claim amounts -- closer to 1 is better}
\[\mathrm{A/E}=\frac{\sum_i N_iY_i}{\sum_i N_i\hat\mu_i}=\frac{\text{observed total (capped) claim amount}}{\text{predicted total claim amount}}\]
\end{block}
\small Evaluated on test policies with $N_i>0$. A/E $>1$: aggregate \textbf{underprediction}; A/E $<1$: aggregate \textbf{overprediction}.
\end{frame}
\begin{frame}{Part B Results: All Seven Models}
\small
\begin{columns}[c,onlytextwidth]
\column{.56\textwidth}
\centering\includegraphics[width=\linewidth]{sev_raw_vs_binned.png}
\column{.42\textwidth}
\begin{tabular}{lr}\toprule Model & Test deviance\\\midrule
Intercept-only&\textit{1.21417}\\\midrule
GLM-Raw&1.23620\\
\textbf{GAM}&\textbf{1.23415}\\
GLM-Binned&1.24448\\
FFNN-Raw&1.25905 {\scriptsize(0.00815)}\\
FFNN-Binned&1.24473 {\scriptsize(0.01387)}\\
CANN-Raw&1.23632 {\scriptsize(0.00052)}\\
CANN-Binned&1.24436 {\scriptsize(0.00047)}\\\bottomrule
\end{tabular}\par
\vspace{5pt}{\scriptsize NN: mean (SD) over 10 seeds.}
\end{columns}
\notefoot{No model beats the intercept-only mean on the test set, although all do on validation (e.g.\ GLM-Raw 1.192 vs.\ 1.206): the severity signal is weak and sample-dependent.}
\end{frame}
\begin{frame}{Part B Results: Within-Architecture Raw vs. Binned}
\small
\begin{tabularx}{\linewidth}{lrrrccX}\toprule
\textbf{Arch.}&\textbf{Raw dev.}&\textbf{Binned dev.}&\textbf{Change}&\textbf{Seeds better}&\textbf{DM $p$}&\textbf{Interpretation}\\\midrule
GLM&\textbf{1.23620}&1.24448&+0.67\%&--&0.10&Bins add parameters; no gain.\\[6pt]
FFNN&1.25905&\textbf{1.24473}&\gain{$-$1.14\%}&9/10&0.034&Bins stabilise a noisy FFNN.\\[6pt]
CANN&\textbf{1.23632}&1.24436&+0.65\%&0/10&0.11&Follows its GLM baseline.\\\bottomrule
\end{tabularx}
\vspace{12pt}
\begin{alertblock}{Main severity finding}
\textbf{Binning does not help severity GLM or CANN}; it only helps the FFNN, whose raw version is the worst model. Differences are small relative to test-sample noise.
\end{alertblock}
\notefoot{Change = (Binned $-$ Raw) / Raw. Severity CANN stops early (best epoch 0--22), so it stays close to its GLM. DM: two-sided test on 3,742 test policies.}
\end{frame}
\begin{frame}{Part B Calibration: A/E on Claim Amounts}
\small
\begin{columns}[T,onlytextwidth]
\column{.55\textwidth}
\begin{tabular}{lrrc}\toprule
Model&Test dev.&A/E&A/E range (seeds)\\\midrule
GLM-Raw&1.23620&0.9966&--\\
GAM&1.23415&0.9994&--\\
GLM-Binned&1.24448&0.9977&--\\
FFNN-Raw&1.25905&1.0005&0.986--1.007\\
FFNN-Binned&1.24473&0.9978&0.980--1.016\\
CANN-Raw&1.23632&0.9940&0.990--1.000\\
CANN-Binned&1.24436&0.9963&0.993--0.999\\\bottomrule
\end{tabular}
\column{.42\textwidth}
\begin{alertblock}{Key observation}
All severity models are within 0.6\% of A/E $=1$ on average, so aggregate calibration does not separate them. FFNN-Raw has the best mean A/E but the worst deviance.
\end{alertblock}
\small A/E on capped claim amounts, test policies with $N_i>0$.
\end{columns}
\end{frame}
%%%%%%%%%%%%%%%%%%%% 6. Discussion and conclusion
\begin{frame}{Discussion: What Can We and Can We Not Infer?}
\small
\textbf{Plausible explanations (not established causal mechanisms)}\\[3pt]
\begin{columns}[T,onlytextwidth]
\column{.5\textwidth}
\textit{Part A: Frequency (large signal, 474k policies)}
\begin{itemize}\setlength\itemsep{3pt}
\item \textbf{GLM:} bins relax the linear functional form.
\item \textbf{FFNN / CANN:} GAM-based bins hand the network a supervised, smoothed nonlinearity it does not fully learn from raw inputs before early stopping.
\item Binned NNs peak earlier (mean best epoch 8--11 vs.\ 17--20).
\end{itemize}
\column{.47\textwidth}
\textit{Part B: Severity (weak signal, 17k policies)}
\begin{itemize}\setlength\itemsep{3pt}
\item \textbf{GLM:} 35 bin coefficients (vs.\ 5 slopes) add variance, not signal.
\item \textbf{FFNN:} bins reduce seed variability of a noisy network.
\item \textbf{CANN:} barely moves from its GLM, so it inherits the GLM ranking.
\end{itemize}
\end{columns}
\vspace{6pt}\begin{alertblock}{Study limitations}
One dataset and one train/validation/test split (severity results are sensitive to it); fixed depth-3 binning; seeds capture optimisation noise, not sampling noise; no PLE; no decile-level calibration.
\end{alertblock}
\end{frame}
\begin{frame}{From Components to Technical Premium}
\small
\begin{columns}[c,onlytextwidth]
\column{.54\textwidth}
\centering\includegraphics[width=.95\linewidth]{premium_gini.png}
\column{.44\textwidth}
\begin{tabular}{lccc}\toprule
Tariff&Gini&\makecell{Gini\\[-2pt]freq.\ only}&Balance\\\midrule
GLM-Raw&0.257&0.259&1.118\\
GAM&0.274&0.276&1.119\\
GLM-Binned&0.271&0.276&1.120\\
FFNN-Raw&0.273&0.278&1.110\\
FFNN-Binned&0.270&0.276&1.112\\
\textbf{CANN-Raw}&0.279&0.282&1.104\\
CANN-Binned&0.272&0.277&1.110\\\bottomrule
\end{tabular}\par
\vspace{4pt}{\scriptsize Pure premium $=\hat\mu^{\rm freq}_i\times\hat\mu^{\rm sev}_i\times1.38$; NN: same seed paired, mean over 10 seeds.}
\end{columns}
\begin{alertblock}{Pure premium finding}
All tariffs rank risk similarly (Gini 0.26--0.28, bootstrap intervals $\pm$0.09): \textbf{Raw vs.\ Binned differences are not significant}. The ranking comes from frequency; adding severity never raises the Gini.
\end{alertblock}
\notefoot{Gini: Lorenz curve of actual uncapped test losses ordered by premium (Holvoet et al.). Balance $>1$: the test set lacks very large claims (max EUR 255k vs.\ 4.1M in training).}
\end{frame}
\begin{frame}{Conclusions and Future Work}
\small
\renewcommand{\arraystretch}{1.25}
\begin{tabularx}{\linewidth}{>{\raggedright\arraybackslash}p{.25\linewidth}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X}\toprule
&\textbf{Part A: Frequency}&\textbf{Part B: Severity}\\\midrule
\textbf{RQ1} Binning helps GLM?&\textbf{Yes:} $-$1.32\% deviance ($p<0.001$)&\textbf{No:} +0.67\% (n.s.)\\
\textbf{RQ2} Binning helps NNs?&\textbf{Yes:} FFNN $-$0.42\%, CANN $-$0.30\% (10/10 seeds)&\textbf{Mixed:} FFNN $-$1.14\%, CANN +0.65\%\\
\textbf{RQ3} Low deviance $\Rightarrow$ A/E$\,\approx1$?&\textbf{No:} best model A/E 1.011; GLMs $\le$1.003&\textbf{No:} all A/E $\approx1$, deviances differ\\
\textbf{RQ4} Same effect in both parts?&\multicolumn{2}{>{\raggedright\arraybackslash}p{.68\linewidth}}{\textbf{No:} binning helps where the signal is strong (frequency), not where it is weak (severity).}\\\bottomrule
\end{tabularx}\par
\vspace{4pt}
\textbf{Technical premium:} binning makes no significant difference to risk ranking (Gini $\approx$ 0.27 for all tariffs).\par
\vspace{3pt}
\textbf{Future work:} repeated splits / cross-validation, tuned bin counts ($\alpha$), PLE, risk-decile calibration.\par
\vspace{5pt}\centering\large Thank you! Questions?
\end{frame}
% references appendix
\appendix
\begin{frame}{References}
\footnotesize
\begin{enumerate}\setlength\itemsep{8pt}
\item Henckaerts, R., Antonio, K., Clijsters, M., and Verbelen, R. (2018). \emph{A data driven binning strategy for the construction of insurance tariff classes}. Scandinavian Actuarial Journal.
\item Holvoet, F., Antonio, K., and Henckaerts, R. (2025). \emph{Neural Networks for Insurance Pricing with Frequency and Severity Data: A Benchmark Study from Data Preprocessing to Technical Tariff}. North American Actuarial Journal. DOI: 10.1080/10920277.2025.2451860.
\item Gorishniy, Y., Rubachev, I., and Babenko, A. (2022). \emph{On Embeddings for Numerical Features in Tabular Deep Learning}. NeurIPS.
\item Diebold, F. X. and Mariano, R. S. (1995). \emph{Comparing Predictive Accuracy}. Journal of Business \& Economic Statistics.
\end{enumerate}
\vspace{15pt}\small\textbf{Data:} freMTPL2freq and freMTPL2sev (CASdatasets 1.2-1).\\
\textbf{Implemented models:} Poisson and Gamma GLM, GAM, FFNN, CANN; PLE discussed only as future work.
\end{frame}
\begin{frame}{Appendix: Part A Training Dynamics}
\begin{columns}[T,onlytextwidth]
\column{.49\textwidth}
\centering\textbf{Raw features}\\[3pt]
\includegraphics[width=\linewidth,height=.61\textheight,keepaspectratio]{raw_learning.png}
\column{.49\textwidth}
\centering\textbf{Binned features}\\[3pt]
\includegraphics[width=\linewidth,height=.61\textheight,keepaspectratio]{binned_learning.png}
\end{columns}
\small\vspace{5pt}
\textbf{Interpretation:} validation deviance, frequency, 10 seeds. CANN starts from its GLM and ends below FFNN; binned inputs reach their best epoch earlier (mean 8--11 vs.\ 17--20) and then overfit.
\end{frame}
\begin{frame}{Appendix: Part B GAM Smooth Effects and Bins}
\centering\includegraphics[width=.8\linewidth,height=.78\textheight,keepaspectratio]{gam_smooth_sev.png}
\notefoot{Severity GAM (Gamma, log link, weights $N_i$). Most severity effects are close to linear, so the bins slice straight lines.}
\end{frame}
\end{document}
