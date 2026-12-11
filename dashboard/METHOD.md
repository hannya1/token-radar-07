# Launch Aperture v3 — method

Sealed DefiLlama snapshot 2026-11-14: 758 protocols. Require symbol=null and TVL>0; exclude Bridge, Canonical Bridge, Liquid Staking, CEX, wrapped/staked name markers and trailing vN. Rank 198 of 207 eligible by implied value, retaining all 40 watchlist rows by replacing lowest non-watchlist rows. Accounting: 758 = 198 ranked + 144 pre-token set aside + 416 token-bearing. 

## Size and bands
128 positive-TVL, positive-cap comps; OLS ln(cap)=6.964566512435219 + 0.5222655485140031 ln(TVL), exponentiated without smearing. Every-fifth TVL split (103/25): OLS median miss 3.7212449541174393x, MAD-Huber 3.8045096366936013x. Seed-20261114 80/20 (102/26): 3.66781864331485x vs 3.672363883123328x. Huber tuning 1.345. Experiment walk-forward: OLS 2.69x, fixed-log-residual Huber delta .5/1: 2.70x/2.84x; random CV 3.65x/3.63x/3.65x. Keep OLS. Runtime splits are not temporal tests.

Residual P25/P75: 0.2925601538761682 / 4.188973812200902; coverage 0.52 on the same residuals; multiply implied by these descriptive factors.

## Odds
Average two ridge-logit predictions 50/50. A: log10 TVL, log1p age, log1p chain count, signed 7d change clipped +/-0.5, missing-date flag, peer log-odds. B adds Ethereum/BSC/Arbitrum/Solana/Base/Polygon/Avalanche/Optimism membership, is-Ethereum and is-L2. Missing age=1 year, 365.25 days/year (experiments:365). Training-only standardization/categories; unseen category intercept=0. No symbol/cap/gecko predictors.

Peer cell=category x chainGroup; priority Ethereum, Solana, BSC, L2, other. L2=Arbitrum/Optimism/Base/zkSync Era/Linea/Scroll. Rate=(positives+10*training global rate)/(n+10), logit clipped [-2,2]. Training removes own cell outcome/count (one occurrence in bootstrap), retaining training global rate. Predictions use full training cells; unseen cells use global rate. Newton/IRLS block solver: max 60, update tolerance 1e-8; intercept initialized at base log-odds. Ridge intercept 1e-8, features/category 2/2.

|Test|Brier / AUC|Round-6 runtime control|
|---|---|---|
|5-fold seed 11, n=758|0.18623546176813657 / 0.7897126630679262|0.187855846061664 / 0.7865567363922628|
|H1 seed 20261114, n=152|0.17751950172252645 / 0.8132246376811594|0.1813278962170584 / 0.8068840579710145|
|H2 seed 7, n=152|0.1926473727516675 / 0.7766461808604038|0.192962831345513 / 0.7755926251097454|
|H3 seed 123, n=152|0.18371901404355304 / 0.7986495844875346|Not runtime supplied; experiment 0.1850 / 0.7948|

Experimental three-seed headline .1858/.7901 differs from runtime seed 11. Paired holdouts won 8/8 (7,123,20261114,5,99,2026,555,31337), mean Brier gain .0024, worst .0003. H2's experimental margin .0004 is thin (runtime .0003154586); this is selection evidence, not prospective confirmation.

Measured B penalty grids for feature 1/2/5, category 2: without peer three-seed means 0.18786909512124142 / 0.1876924557001484 / 0.1873840425578336; with peer seed 11: 0.18743872550210025 / 0.1872723465103852 / 0.18697182362150855. Supplied approximations did not reproduce (unresolved); retain 2/2. Proof lists every term; unavailable second tests explicit.

## Bootstrap and economics
B=200, mulberry32 seed 20261211. Independently resample 758 protocols and 128 comps; rebuild peer tables/LOO and refit both logits/OLS. Rerank with watchlist guarantee; absent top-198 rank=199. Linear-interpolated P10/P90 ranks/values; fractional ranks valid; weight SE=sample SD. Refit sensitivity is not launch uncertainty.

Drop=implied*.075/2000; net=drop-28; net/h=net/2.25. Deposit $100, 12 weeks, 10 category-aware cost/time/tx steps; totals $28/135 min/12 txs. FARM >=$100/h:31; MARGINAL >=0:153; SKIP:14. T-bill same-capital gain=100*(1.05**(12/52)-1)=1.132289278263654 USD. Dials scale allocation and T-bill with deposit; show gas and T-bill break-even shares, without refitting.

Outcome=current token presence, not future launch/timing/airdrop probability. CV targets Brier <=.175 and AUC >=.80 missed. Ensemble beats round 6 but cannot reproduce top-10 claimed .159-.172 honestly from this snapshot; their source is withheld. Equal sharing/principal recovery assumed; fees, dilution, losses, lockups and labor excluded. Routes hypothetical; verify actions/eligibility. Fresh HTML mirror precedes generated data.js text cut.
