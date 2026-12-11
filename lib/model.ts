// Round 7: authored here from the final design. No network or external dependencies.
export const AS_OF = '2026-11-14';
export interface Protocol {
  slug: string; name: string; category: string; chains: string[];
  tvl_usd: number | null; change_7d: number | null; listed_at: string | null;
  symbol: string | null; mcap_usd: number | null; gecko_id: string | null;
}
export const BASE_FEATURES = ['log10 TVL', 'log1p age', 'log1p chain count', '7d change clipped +/-0.5', 'missing date'];
const IDENTITIES = ['Ethereum', 'BSC', 'Arbitrum', 'Solana', 'Base', 'Polygon', 'Avalanche', 'Optimism'];
const L2 = new Set(['Arbitrum', 'Optimism', 'Base', 'zkSync Era', 'Linea', 'Scroll']);
export const CHAIN_FEATURES = [...BASE_FEATURES, ...IDENTITIES, 'is Ethereum', 'is L2'];
export const PEER_NAME = 'LOO category x chainGroup peer log-odds';
export const featureNames = (chain: boolean, peer = true) => [...(chain ? CHAIN_FEATURES : BASE_FEATURES), ...(peer ? [PEER_NAME] : [])];
export const SIZE_CURVE = [6.964567, 0.522266];
export const clip = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
export const token = (p: Protocol) => Number(p.symbol !== null);
export const sigmoid = (z: number) => 1 / (1 + Math.exp(-clip(z, -30, 30)));
export const logOdds = (rate: number) => clip(Math.log(rate / (1 - rate)), -2, 2);
export function chainGroup(p: Protocol): string {
  for (const [chain, group] of [['Ethereum', 'eth'], ['Solana', 'sol'], ['BSC', 'bsc']]) if (p.chains.includes(chain)) return group;
  return p.chains.some(c => L2.has(c)) ? 'l2' : 'other';
}
export const peerCell = (p: Protocol) => `${p.category}|${chainGroup(p)}`;
export const PEER_DEFINITION = {
  cell: 'category x chainGroup; priority Ethereum, Solana, BSC, L2, other',
  l2: [...L2], k: 10, clip_logit: [-2, 2],
  training: 'Remove this observation (one occurrence, including in resamples) from cell n and pos; keep training global rate.',
  prediction: 'Full training cell counts; unseen cell uses training global rate.',
  terciles: 'Training-only log10 TVL order statistics at floor(n/3), floor(2n/3); recorded for dropped size-cell variant only.',
};
export interface PeerTable {global_rate: number; k: number; cells: Record<string, {n: number; pos: number}>; terciles: number[]}
export function buildPeer(rows: Protocol[]): PeerTable {
  const cells: PeerTable['cells'] = {};
  for (const p of rows) {
    const key = peerCell(p);
    cells[key] ??= {n: 0, pos: 0};
    cells[key].n++; cells[key].pos += token(p);
  }
  const sizes = rows.map(p => Math.log10(Math.max(1, p.tvl_usd ?? 1))).sort((a, b) => a - b);
  return {global_rate: rows.reduce((s, p) => s + token(p), 0) / rows.length, k: 10,
    cells: Object.fromEntries(Object.entries(cells).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)),
    terciles: [sizes[Math.floor(rows.length / 3)], sizes[Math.floor(2 * rows.length / 3)]]};
}
export function peerFeature(p: Protocol, table: PeerTable, training = false): number {
  const cell = table.cells[peerCell(p)];
  if (training && !cell) throw Error('LOO requested for a row outside its training table');
  const n = (cell?.n ?? 0) - Number(training), pos = (cell?.pos ?? 0) - (training ? token(p) : 0);
  return logOdds((pos + table.k * table.global_rate) / (n + table.k));
}
export function features(p: Protocol, chain: boolean, peer: PeerTable | null, training = false): number[] {
  const age = p.listed_at === null ? 1 : Math.max(0, (Date.parse(AS_OF) - Date.parse(p.listed_at)) / (365.25 * 86400000));
  if (!Number.isFinite(age)) throw Error(`Invalid listed_at for ${p.slug}`);
  const x = [Math.log10(Math.max(1, p.tvl_usd ?? 1)), Math.log1p(age), Math.log1p(p.chains.length),
    clip(p.change_7d ?? 0, -0.5, 0.5), Number(p.listed_at === null)];
  if (chain) x.push(...IDENTITIES.map(c => Number(p.chains.includes(c))), Number(p.chains.includes('Ethereum')), Number(p.chains.some(c => L2.has(c))));
  if (peer) x.push(peerFeature(p, peer, training));
  return x;
}
export interface Logit {
  chain: boolean; means: number[]; scales: number[]; weights: number[];
  category_intercepts: Record<string, number>; penalties: {intercept: number; feature: number; category: number}; peer: PeerTable | null;
}
function solve(matrix: number[][], rhs: number[]): number[] {
  const a = matrix.map((row, i) => [...row, rhs[i]]), n = rhs.length;
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(a[r][col]) > Math.abs(a[pivot][col])) pivot = r;
    [a[col], a[pivot]] = [a[pivot], a[col]];
    if (Math.abs(a[col][col]) < 1e-14) throw Error('Singular Newton system');
    for (let r = col + 1; r < n; r++) {
      const ratio = a[r][col] / a[col][col];
      for (let c = col; c <= n; c++) a[r][c] -= ratio * a[col][c];
    }
  }
  const answer = Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let value = a[r][n];
    for (let c = r + 1; c < n; c++) value -= a[r][c] * answer[c];
    answer[r] = value / a[r][r];
  }
  return answer;
}
export function fitLogit(rows: Protocol[], chain = false, usePeer = true, featurePenalty = 2, categoryPenalty = 2): Logit {
  const peer = usePeer ? buildPeer(rows) : null;
  const raw = rows.map(p => features(p, chain, peer, true));
  const means = raw[0].map((_, j) => raw.reduce((s, row) => s + row[j], 0) / rows.length);
  const scales = means.map((mu, j) => Math.sqrt(raw.reduce((s, row) => s + (row[j] - mu) ** 2, 0) / rows.length) || 1);
  const x = raw.map(row => [1, ...row.map((v, j) => (v - means[j]) / scales[j])]);
  const categories = [...new Set(rows.map(p => p.category))].sort();
  const categoryIndex = rows.map(p => categories.indexOf(p.category));
  const d = x[0].length, nc = categories.length;
  const w = Array(d).fill(0), cw = Array(nc).fill(0);
  const rate = rows.reduce((s, p) => s + token(p), 0) / rows.length;
  if (!(rate > 0 && rate < 1)) throw Error('Training set needs both outcomes');
  w[0] = Math.log(rate / (1 - rate));
  const penalties = w.map((_, j) => j ? featurePenalty : 1e-8);
  for (let iteration = 0; iteration < 60; iteration++) {
    const gradient = w.map((v, j) => v * penalties[j]), cg = cw.map(v => v * categoryPenalty);
    const h = w.map((_, j) => w.map((_, k) => j === k ? penalties[j] : 0));
    const cross = w.map(() => Array(nc).fill(0)), diagonal = cw.map(() => categoryPenalty);
    for (let i = 0; i < rows.length; i++) {
      const row = x[i], c = categoryIndex[i];
      let z = cw[c];
      for (let j = 0; j < d; j++) z += w[j] * row[j];
      const probability = sigmoid(z), error = probability - token(rows[i]), variance = probability * (1 - probability);
      cg[c] += error; diagonal[c] += variance;
      for (let j = 0; j < d; j++) {
        gradient[j] += error * row[j]; cross[j][c] += variance * row[j];
        for (let k = 0; k <= j; k++) h[j][k] += variance * row[j] * row[k];
      }
    }
    for (let j = 0; j < d; j++) for (let k = 0; k < j; k++) h[k][j] = h[j][k];
    // Schur complement eliminates category intercepts without a large dense solve.
    for (let c = 0; c < nc; c++) for (let j = 0; j < d; j++) {
      gradient[j] -= cross[j][c] * cg[c] / diagonal[c];
      for (let k = 0; k < d; k++) h[j][k] -= cross[j][c] * cross[k][c] / diagonal[c];
    }
    const delta = solve(h, gradient);
    const cd = cg.map((g, c) => (g - cross.reduce((s, row, j) => s + row[c] * delta[j], 0)) / diagonal[c]);
    w.forEach((_, j) => w[j] -= delta[j]); cw.forEach((_, c) => cw[c] -= cd[c]);
    if (Math.max(...delta.map(Math.abs), ...cd.map(Math.abs)) < 1e-8) break;
    if (iteration === 59) throw Error('Newton/IRLS did not converge within 60 iterations');
  }
  return {chain, means, scales, weights: w, category_intercepts: Object.fromEntries(categories.map((c, i) => [c, cw[i]])),
    penalties: {intercept: 1e-8, feature: featurePenalty, category: categoryPenalty}, peer};
}
export function predict(model: Logit, row: Protocol): number {
  const raw = features(row, model.chain, model.peer);
  return sigmoid(model.weights[0] + raw.reduce((s, v, j) => s + model.weights[j + 1] * (v - model.means[j]) / model.scales[j], 0) + (model.category_intercepts[row.category] ?? 0));
}
export const fitEnsemble = (rows: Protocol[], peer = true) => [fitLogit(rows, false, peer), fitLogit(rows, true, peer)];
export const ensembleOdds = (models: Logit[], row: Protocol) => (predict(models[0], row) + predict(models[1], row)) / 2;
export function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let bits = Math.imul(state ^ (state >>> 15), state | 1);
    bits ^= bits + Math.imul(bits ^ (bits >>> 7), bits | 61);
    return ((bits ^ (bits >>> 14)) >>> 0) / 4294967296;
  };
}
export function shuffled<T>(rows: T[], seed: number): T[] {
  const result = [...rows], random = mulberry32(seed);
  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1)); [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}
function scoreMetrics(p: number[], y: number[], baseline: number[]) {
  const brier = (values: number[]) => values.reduce((s, v, i) => s + (v - y[i]) ** 2, 0) / y.length;
  const sorted = p.map((v, i) => ({v, y: y[i]})).sort((a, b) => a.v - b.v);
  let rankSum = 0;
  for (let i = 0; i < sorted.length;) {
    let end = i + 1;
    while (end < sorted.length && sorted[end].v === sorted[i].v) end++;
    for (let j = i; j < end; j++) rankSum += sorted[j].y * (i + 1 + end) / 2;
    i = end;
  }
  const pos = y.reduce((s, v) => s + v, 0);
  return {brier: brier(p), auc: (rankSum - pos * (pos + 1) / 2) / (pos * (y.length - pos)),
    constant_baseline_brier: brier(baseline), constant_baseline_auc: 0.5, n_test: y.length};
}
export function validate(rows: Protocol[], seed = 11, holdout = false, component: boolean | null = null, peer = true, feature = 2, category = 2) {
  const order = shuffled(rows.map((_, i) => i), seed), probabilities = Array(rows.length).fill(0), baselines = [...probabilities];
  function evaluate(train: Protocol[], test: number[]) {
    const models = component === null ? fitEnsemble(train, peer) : [fitLogit(train, component, peer, feature, category)];
    const base = train.reduce((s, p) => s + token(p), 0) / train.length;
    for (const i of test) {
      probabilities[i] = component === null ? ensembleOdds(models, rows[i]) : predict(models[0], rows[i]);
      baselines[i] = base;
    }
  }
  let testRows = order;
  if (holdout) {
    const cut = Math.floor(rows.length * 0.8); testRows = order.slice(cut);
    evaluate(order.slice(0, cut).map(i => rows[i]), testRows);
  } else {
    for (let fold = 0; fold < 5; fold++) {
      const test = new Set(order.filter((_, j) => j % 5 === fold));
      evaluate(rows.filter((_, i) => !test.has(i)), [...test]);
    }
    testRows = rows.map((_, i) => i);
  }
  return scoreMetrics(testRows.map(i => probabilities[i]), testRows.map(i => token(rows[i])), testRows.map(i => baselines[i]));
}
export function percentile(values: number[], percent: number): number {
  const sorted = [...values].sort((a, b) => a - b), index = (sorted.length - 1) * percent / 100;
  return sorted[Math.floor(index)] + (sorted[Math.ceil(index)] - sorted[Math.floor(index)]) * (index % 1);
}
export const median = (values: number[]) => percentile(values, 50);
export function ols(x: number[], y: number[], weights = x.map(() => 1)): number[] {
  const total = weights.reduce((s, v) => s + v, 0);
  const mx = x.reduce((s, v, i) => s + v * weights[i], 0) / total, my = y.reduce((s, v, i) => s + v * weights[i], 0) / total;
  const slope = x.reduce((s, v, i) => s + weights[i] * (v - mx) * (y[i] - my), 0) / x.reduce((s, v, i) => s + weights[i] * (v - mx) ** 2, 0);
  return [my - slope * mx, slope];
}
export function huber(x: number[], y: number[]): number[] {
  let fit = ols(x, y);
  for (let iteration = 0; iteration < 60; iteration++) {
    const residuals = y.map((v, i) => v - fit[0] - fit[1] * x[i]), center = median(residuals);
    const scale = 1.4826 * median(residuals.map(v => Math.abs(v - center))) || 1;
    const next = ols(x, y, residuals.map(v => Math.min(1, 1.345 * scale / Math.abs(v))));
    const delta = Math.max(...next.map((v, i) => Math.abs(v - fit[i])));
    fit = next;
    if (delta < 1e-8) break;
  }
  return fit;
}
export function sizeFit(rows: Protocol[], robust = false): number[] {
  if (rows.some(p => !(p.tvl_usd! > 0 && p.mcap_usd! > 0))) throw Error('Size fit requires positive TVL and market cap');
  return (robust ? huber : ols)(rows.map(p => Math.log(p.tvl_usd!)), rows.map(p => Math.log(p.mcap_usd!)));
}
export const curveUsd = (tvl: number, fit = SIZE_CURVE) => Math.exp(fit[0] + fit[1] * Math.log(tvl));
export function standardDeviation(values: number[]): number {
  const mean = values.reduce((s, v) => s + v, 0) / values.length;
  return Math.sqrt(values.reduce((s, v) => s + (v - mean) ** 2, 0) / (values.length - 1));
}
export const FARM = {drop_share: 0.075, farmers: 2000, deposit_usd: 100, gas_usd: 28, hours: 2.25, weeks: 12, annual_tbill_rate: 0.05};
export const TBILL_GAIN = FARM.deposit_usd * ((1 + FARM.annual_tbill_rate) ** (FARM.weeks / 52) - 1);
export interface FarmStep {action: string; costUsd: number; minutes: number; txCount: number}
export function farmSteps(name: string, chain: string, category: string): FarmStep[] {
  const routes: Record<string, string[]> = {
    Dexs: [`Swap a small part of the $100 budget on ${name}`, 'Provide liquidity within the remaining deposit budget; inspect impermanent loss', 'Review pool depth and rebalance only within the original budget', 'Remove liquidity and settle swaps; inspect any claim eligibility'],
    Lending: [`Supply the $100 budget to ${name}; check withdrawal terms`, 'Borrow a small amount only if supported; maintain a conservative health factor', 'Review collateral and repay debt if liquidation risk rises', 'Repay all debt and withdraw the supply; inspect any claim eligibility'],
    Yield: [`Deposit the $100 budget into a supported ${name} strategy`, 'Stake receipts only if supported after checking lockups and strategy risks', 'Inspect strategy performance and compound supported rewards', 'Unstake receipts and redeem the strategy; inspect any claim eligibility'],
    Derivatives: [`Fund ${name} within the $100 budget; inspect margin requirements`, 'Open a small position and hedge only if supported; account for trading fees', 'Review margin and hedge exposure; reduce liquidation risk', 'Close positions and hedges and withdraw; inspect any claim eligibility'],
    Restaking: [`Deposit the $100 budget into a supported ${name} restaking route`, 'Restake only after reviewing operators, slashing risk and withdrawal delays', 'Review operator exposure and supported rewards', 'Request unstaking before the delay, then redeem; inspect any claim eligibility'],
    default: [`Deposit the $100 budget into a supported ${name} product`, 'Activate a supported rewards route after reading lockup conditions', 'Review usage and maintain activity within the original $100 budget', 'Withdraw at week 12 if permitted; inspect any claim eligibility'],
  };
  const key = category === 'Yield Aggregator' ? 'Yield' : category === 'Liquid Restaking' ? 'Restaking' : category;
  const route = routes[key] ?? routes.default;
  const actions = [`Inspect ${name} on ${chain}; verify the official app, contracts and risk disclosures`,
    `Bridge to ${chain} if required; reserve gas separately from the $100 deposit`,
    `Swap to a supported deposit asset on ${chain}; check approval limits`, route[0],
    `Check whether ${name} offers points; record rules without assuming a token or drop`, route[1],
    'Set a week-6 reminder and record position and withdrawal conditions', route[2],
    'Review supported rewards and eligibility across 12 weeks without adding unbudgeted capital', route[3]];
  const costs = [0, 4, 3, 6, 0, 5, 0, 4, 3, 3], minutes = [5, 15, 10, 10, 5, 10, 5, 15, 20, 40], txs = [0, 1, 2, 2, 0, 1, 0, 1, 3, 2];
  return actions.map((action, i) => ({action, costUsd: costs[i], minutes: minutes[i], txCount: txs[i]}));
}
export function stepText(step: FarmStep): string {
  const result = `${step.action} Cost: $${step.costUsd}. Time: ${step.minutes} min. Txs: ${step.txCount}.`;
  if (result.length < 20 || result.length > 600) throw Error('Farm step violates length contract');
  return result;
}
export function farmPlan(name: string, chain: string, category: string, implied: number) {
  const dropUsd = implied * FARM.drop_share / FARM.farmers, netUsd = dropUsd - FARM.gas_usd, netPerHourUsd = netUsd / FARM.hours;
  const steps = farmSteps(name, chain, category);
  if (steps.reduce((s, v) => s + v.costUsd, 0) !== 28 || steps.reduce((s, v) => s + v.minutes, 0) !== 135) throw Error('Farm budget mismatch');
  return {dropUsd, netUsd, netPerHourUsd, verdict: netPerHourUsd >= 100 ? 'FARM' : netPerHourUsd >= 0 ? 'MARGINAL' : 'SKIP',
    gasUsd: 28, hours: 2.25, weeks: 12, steps, txCount: steps.reduce((s, v) => s + v.txCount, 0),
    tbillGainUsd: TBILL_GAIN, netMinusTbillUsd: netUsd - TBILL_GAIN};
}
// Full-sample constants, generated from this session’s implementation; independently checked on every run.
export const RECORDED_LOGITS: Logit[] = [
  {"chain":false,"means":[7.702070502697378,0.9632253393623191,1.2855786156483924,-0.3551114775725594,0.14907651715039577,0.19242480213044422],"scales":[0.785123612633641,0.44811679277633887,0.8376306580040118,0.3291993484441043,0.35616387967437513,0.6441125033191515],"weights":[0.2799682467190507,0.20779496163619504,0.682698327725873,0.20810878339435646,-0.168252718687217,0.6051779833422611,0.4264643278425175],"category_intercepts":{"AI Agents":0.34769959586508,"Algo-Stables":0.18103836960266856,"Anchor BTC":-0.10776062251160835,"Basis Trading":0.6392707989745557,"Bridge":-0.41210059233028085,"CDP":-0.1546758261581621,"CDP Manager":-0.21666824003066393,"CEX":-1.2652069854861894,"Canonical Bridge":-0.5248910448036863,"CeDeFi":-0.2569935739630868,"Chain":-0.5247425048714387,"Collateral Management":0.24443908096225214,"Collateral Markets":-0.2831810913584683,"Cross Chain Bridge":0.2736855316402722,"Crypto Card Issuer":-0.08804961662536084,"DOR":0.17683173586357157,"Decentralized AI":0.2950983743849195,"Decentralized BTC":-0.21717757476853677,"Derivatives":0.13662828879431196,"Dexs":0.6652254791013757,"Dual-Token Stablecoin":-0.15843151512361575,"Farm":-0.12611569229531716,"Governance Incentives":0.01910555217253789,"Indexes":0.0546189310116394,"Insurance":-0.06707573588186588,"Interest Rate Derivatives":-0.17013229956843923,"Launchpad":0.5163484427582138,"Lending":0.5342274544954184,"Leveraged Farming":0.3540448359100329,"Liquid Restaking":0.07273258019144707,"Liquid Staking":-0.21639445848688715,"Liquidity Manager":0.015618319079898604,"NFT Marketplace":0.13993682973108043,"OTC Marketplace":-0.15499267911423711,"Onchain Capital Allocator":-0.4504889940486815,"Options":0.5047822555733159,"Options Vault":-0.20289089457655274,"Payments":-0.14599019982855627,"Prediction Market":-0.19574467038009152,"Privacy":0.181396961587982,"RWA":0.1488257606657419,"Reserve Currency":0.13511929613820514,"Restaked BTC":-0.2416929225534857,"Restaking":0.2659077150108534,"Risk Curators":-0.5063694862339158,"Stablecoin Issuer":0.23601771732138352,"Stablecoin Wrapper":-0.24772951418367736,"Staking Pool":-0.12921343357990558,"Synthetics":0.4462164824630163,"Token Locker":0.36791103792684265,"Uncollateralized Lending":-0.12523307314527243,"Yield":0.30936371144765923,"Yield Aggregator":-0.0721478953664499},"penalties":{"intercept":1e-8,"feature":2,"category":2},"peer":{"global_rate":0.5488126649076517,"k":10,"cells":{"AI Agents|eth":{"n":2,"pos":2},"Algo-Stables|eth":{"n":2,"pos":2},"Anchor BTC|eth":{"n":3,"pos":2},"Anchor BTC|other":{"n":1,"pos":0},"Basis Trading|eth":{"n":12,"pos":6},"Basis Trading|l2":{"n":1,"pos":1},"Basis Trading|other":{"n":4,"pos":2},"Basis Trading|sol":{"n":4,"pos":4},"Bridge|eth":{"n":32,"pos":23},"Bridge|l2":{"n":2,"pos":1},"Bridge|other":{"n":20,"pos":3},"Bridge|sol":{"n":1,"pos":0},"CDP Manager|eth":{"n":2,"pos":1},"CDP|eth":{"n":12,"pos":8},"CDP|l2":{"n":1,"pos":0},"CDP|other":{"n":7,"pos":2},"CEX|eth":{"n":56,"pos":14},"Canonical Bridge|eth":{"n":29,"pos":15},"Canonical Bridge|l2":{"n":1,"pos":0},"Canonical Bridge|other":{"n":2,"pos":2},"CeDeFi|eth":{"n":3,"pos":1},"Chain|eth":{"n":3,"pos":2},"Chain|other":{"n":5,"pos":1},"Collateral Management|eth":{"n":1,"pos":1},"Collateral Markets|eth":{"n":1,"pos":0},"Cross Chain Bridge|eth":{"n":7,"pos":6},"Crypto Card Issuer|l2":{"n":1,"pos":1},"Crypto Card Issuer|other":{"n":1,"pos":0},"DOR|eth":{"n":1,"pos":1},"Decentralized AI|other":{"n":1,"pos":1},"Decentralized BTC|eth":{"n":3,"pos":1},"Derivatives|eth":{"n":6,"pos":3},"Derivatives|l2":{"n":5,"pos":4},"Derivatives|other":{"n":10,"pos":5},"Derivatives|sol":{"n":5,"pos":1},"Dexs|eth":{"n":25,"pos":23},"Dexs|l2":{"n":7,"pos":6},"Dexs|other":{"n":52,"pos":34},"Dexs|sol":{"n":15,"pos":10},"Dual-Token Stablecoin|eth":{"n":1,"pos":1},"Dual-Token Stablecoin|other":{"n":2,"pos":1},"Dual-Token Stablecoin|sol":{"n":1,"pos":0},"Farm|eth":{"n":2,"pos":0},"Farm|other":{"n":3,"pos":2},"Governance Incentives|other":{"n":1,"pos":0},"Governance Incentives|sol":{"n":1,"pos":1},"Indexes|eth":{"n":6,"pos":5},"Insurance|eth":{"n":1,"pos":1},"Insurance|other":{"n":1,"pos":0},"Interest Rate Derivatives|l2":{"n":1,"pos":0},"Launchpad|eth":{"n":3,"pos":3},"Launchpad|l2":{"n":1,"pos":1},"Lending|eth":{"n":33,"pos":29},"Lending|l2":{"n":2,"pos":2},"Lending|other":{"n":34,"pos":25},"Lending|sol":{"n":6,"pos":3},"Leveraged Farming|eth":{"n":4,"pos":2},"Leveraged Farming|l2":{"n":1,"pos":1},"Leveraged Farming|other":{"n":1,"pos":1},"Liquid Restaking|eth":{"n":8,"pos":5},"Liquid Restaking|sol":{"n":1,"pos":1},"Liquid Staking|eth":{"n":20,"pos":16},"Liquid Staking|l2":{"n":1,"pos":1},"Liquid Staking|other":{"n":29,"pos":14},"Liquid Staking|sol":{"n":28,"pos":9},"Liquidity Manager|eth":{"n":4,"pos":2},"Liquidity Manager|l2":{"n":2,"pos":1},"Liquidity Manager|other":{"n":1,"pos":1},"Liquidity Manager|sol":{"n":1,"pos":1},"NFT Marketplace|eth":{"n":1,"pos":1},"OTC Marketplace|other":{"n":1,"pos":0},"Onchain Capital Allocator|eth":{"n":22,"pos":8},"Onchain Capital Allocator|l2":{"n":2,"pos":1},"Onchain Capital Allocator|other":{"n":3,"pos":0},"Onchain Capital Allocator|sol":{"n":2,"pos":0},"Options Vault|eth":{"n":1,"pos":0},"Options|eth":{"n":2,"pos":2},"Options|l2":{"n":1,"pos":1},"Payments|eth":{"n":2,"pos":2},"Payments|other":{"n":1,"pos":0},"Prediction Market|l2":{"n":1,"pos":1},"Prediction Market|other":{"n":2,"pos":0},"Privacy|eth":{"n":4,"pos":3},"RWA|eth":{"n":18,"pos":11},"RWA|l2":{"n":3,"pos":1},"RWA|other":{"n":10,"pos":4},"RWA|sol":{"n":2,"pos":1},"Reserve Currency|eth":{"n":1,"pos":1},"Restaked BTC|eth":{"n":2,"pos":1},"Restaked BTC|other":{"n":1,"pos":0},"Restaking|eth":{"n":1,"pos":1},"Restaking|other":{"n":3,"pos":1},"Restaking|sol":{"n":2,"pos":2},"Risk Curators|eth":{"n":33,"pos":5},"Risk Curators|l2":{"n":3,"pos":0},"Risk Curators|other":{"n":2,"pos":0},"Risk Curators|sol":{"n":1,"pos":0},"Stablecoin Issuer|eth":{"n":1,"pos":1},"Stablecoin Wrapper|eth":{"n":2,"pos":0},"Staking Pool|eth":{"n":2,"pos":2},"Staking Pool|other":{"n":6,"pos":1},"Staking Pool|sol":{"n":3,"pos":2},"Synthetics|eth":{"n":2,"pos":2},"Synthetics|other":{"n":1,"pos":1},"Token Locker|eth":{"n":5,"pos":5},"Uncollateralized Lending|eth":{"n":1,"pos":0},"Yield Aggregator|eth":{"n":16,"pos":10},"Yield Aggregator|l2":{"n":1,"pos":1},"Yield Aggregator|other":{"n":4,"pos":2},"Yield Aggregator|sol":{"n":2,"pos":1},"Yield|eth":{"n":26,"pos":16},"Yield|l2":{"n":2,"pos":1},"Yield|other":{"n":8,"pos":5},"Yield|sol":{"n":3,"pos":1}},"terciles":[7.236349144035385,7.902100330005583]}},
  {"chain":true,"means":[7.702070502697378,0.9632253393623191,1.2855786156483924,-0.3551114775725594,0.14907651715039577,0.5593667546174143,0,0.24802110817941952,0.20052770448548812,0.23218997361477572,0.16094986807387862,0.16490765171503957,0.15435356200527706,0.5593667546174143,0.31926121372031663,0.19242480213044422],"scales":[0.785123612633641,0.44811679277633887,0.8376306580040118,0.3291993484441043,0.35616387967437513,0.4964630786334429,1,0.43186414307843674,0.4003952350106904,0.4222295462986296,0.36748470449922005,0.3710971815048871,0.36128733703461197,0.4964630786334429,0.46619040223297914,0.6441125033191515],"weights":[0.27599731579746284,0.20732425222461004,0.6736128587473992,-0.4954549816969028,-0.18245606319675756,0.5869089185769398,0.07187061336134484,0,0.04868245717677822,-0.016157826370932257,0.23523166237044985,0.32558395622967046,0.09905520280017366,0.1798225454660836,0.07187061336134593,0.10022139974151609,0.3644468871410344],"category_intercepts":{"AI Agents":0.30318452313523225,"Algo-Stables":0.2259747479437247,"Anchor BTC":-0.03799801135752881,"Basis Trading":0.6461865632715669,"Bridge":-0.36076298271974944,"CDP":-0.07375743592834218,"CDP Manager":-0.32362381502265664,"CEX":-1.3978687734575472,"Canonical Bridge":-0.5956491751378516,"CeDeFi":-0.16766121218880212,"Chain":-0.51119471072381,"Collateral Management":0.22739912808550755,"Collateral Markets":-0.299181415702271,"Cross Chain Bridge":0.20195445201777895,"Crypto Card Issuer":-0.09258369574762003,"DOR":0.1941378397508699,"Decentralized AI":0.3087821117809434,"Decentralized BTC":-0.1755336160393089,"Derivatives":0.145859548609185,"Dexs":0.7893544366920198,"Dual-Token Stablecoin":-0.13010616509865175,"Farm":-0.06813411997465152,"Governance Incentives":0.04724838690916846,"Indexes":0.07040757839663905,"Insurance":-0.06242606669362539,"Interest Rate Derivatives":-0.1902789904610517,"Launchpad":0.4425780698640431,"Lending":0.6802223253968417,"Leveraged Farming":0.3663259286824824,"Liquid Restaking":0.09393363624750695,"Liquid Staking":-0.09888207044568909,"Liquidity Manager":-0.018403351316306327,"NFT Marketplace":0.15880302969636373,"OTC Marketplace":-0.1384012368696392,"Onchain Capital Allocator":-0.5398271072047299,"Options":0.5526685280812978,"Options Vault":-0.18333198245328491,"Payments":-0.18023154966477897,"Prediction Market":-0.21695412772005568,"Privacy":0.08606560856031892,"RWA":0.16838615605426893,"Reserve Currency":0.12301543552087421,"Restaked BTC":-0.19606157153527498,"Restaking":0.3552811364959157,"Risk Curators":-0.7460509120922276,"Stablecoin Issuer":0.22423803152224106,"Stablecoin Wrapper":-0.2289054640352161,"Staking Pool":-0.06357232311255774,"Synthetics":0.3435880927289054,"Token Locker":0.259911579032516,"Uncollateralized Lending":-0.1352668479622563,"Yield":0.34834501567522874,"Yield Aggregator":-0.131203158105972},"penalties":{"intercept":1e-8,"feature":2,"category":2},"peer":{"global_rate":0.5488126649076517,"k":10,"cells":{"AI Agents|eth":{"n":2,"pos":2},"Algo-Stables|eth":{"n":2,"pos":2},"Anchor BTC|eth":{"n":3,"pos":2},"Anchor BTC|other":{"n":1,"pos":0},"Basis Trading|eth":{"n":12,"pos":6},"Basis Trading|l2":{"n":1,"pos":1},"Basis Trading|other":{"n":4,"pos":2},"Basis Trading|sol":{"n":4,"pos":4},"Bridge|eth":{"n":32,"pos":23},"Bridge|l2":{"n":2,"pos":1},"Bridge|other":{"n":20,"pos":3},"Bridge|sol":{"n":1,"pos":0},"CDP Manager|eth":{"n":2,"pos":1},"CDP|eth":{"n":12,"pos":8},"CDP|l2":{"n":1,"pos":0},"CDP|other":{"n":7,"pos":2},"CEX|eth":{"n":56,"pos":14},"Canonical Bridge|eth":{"n":29,"pos":15},"Canonical Bridge|l2":{"n":1,"pos":0},"Canonical Bridge|other":{"n":2,"pos":2},"CeDeFi|eth":{"n":3,"pos":1},"Chain|eth":{"n":3,"pos":2},"Chain|other":{"n":5,"pos":1},"Collateral Management|eth":{"n":1,"pos":1},"Collateral Markets|eth":{"n":1,"pos":0},"Cross Chain Bridge|eth":{"n":7,"pos":6},"Crypto Card Issuer|l2":{"n":1,"pos":1},"Crypto Card Issuer|other":{"n":1,"pos":0},"DOR|eth":{"n":1,"pos":1},"Decentralized AI|other":{"n":1,"pos":1},"Decentralized BTC|eth":{"n":3,"pos":1},"Derivatives|eth":{"n":6,"pos":3},"Derivatives|l2":{"n":5,"pos":4},"Derivatives|other":{"n":10,"pos":5},"Derivatives|sol":{"n":5,"pos":1},"Dexs|eth":{"n":25,"pos":23},"Dexs|l2":{"n":7,"pos":6},"Dexs|other":{"n":52,"pos":34},"Dexs|sol":{"n":15,"pos":10},"Dual-Token Stablecoin|eth":{"n":1,"pos":1},"Dual-Token Stablecoin|other":{"n":2,"pos":1},"Dual-Token Stablecoin|sol":{"n":1,"pos":0},"Farm|eth":{"n":2,"pos":0},"Farm|other":{"n":3,"pos":2},"Governance Incentives|other":{"n":1,"pos":0},"Governance Incentives|sol":{"n":1,"pos":1},"Indexes|eth":{"n":6,"pos":5},"Insurance|eth":{"n":1,"pos":1},"Insurance|other":{"n":1,"pos":0},"Interest Rate Derivatives|l2":{"n":1,"pos":0},"Launchpad|eth":{"n":3,"pos":3},"Launchpad|l2":{"n":1,"pos":1},"Lending|eth":{"n":33,"pos":29},"Lending|l2":{"n":2,"pos":2},"Lending|other":{"n":34,"pos":25},"Lending|sol":{"n":6,"pos":3},"Leveraged Farming|eth":{"n":4,"pos":2},"Leveraged Farming|l2":{"n":1,"pos":1},"Leveraged Farming|other":{"n":1,"pos":1},"Liquid Restaking|eth":{"n":8,"pos":5},"Liquid Restaking|sol":{"n":1,"pos":1},"Liquid Staking|eth":{"n":20,"pos":16},"Liquid Staking|l2":{"n":1,"pos":1},"Liquid Staking|other":{"n":29,"pos":14},"Liquid Staking|sol":{"n":28,"pos":9},"Liquidity Manager|eth":{"n":4,"pos":2},"Liquidity Manager|l2":{"n":2,"pos":1},"Liquidity Manager|other":{"n":1,"pos":1},"Liquidity Manager|sol":{"n":1,"pos":1},"NFT Marketplace|eth":{"n":1,"pos":1},"OTC Marketplace|other":{"n":1,"pos":0},"Onchain Capital Allocator|eth":{"n":22,"pos":8},"Onchain Capital Allocator|l2":{"n":2,"pos":1},"Onchain Capital Allocator|other":{"n":3,"pos":0},"Onchain Capital Allocator|sol":{"n":2,"pos":0},"Options Vault|eth":{"n":1,"pos":0},"Options|eth":{"n":2,"pos":2},"Options|l2":{"n":1,"pos":1},"Payments|eth":{"n":2,"pos":2},"Payments|other":{"n":1,"pos":0},"Prediction Market|l2":{"n":1,"pos":1},"Prediction Market|other":{"n":2,"pos":0},"Privacy|eth":{"n":4,"pos":3},"RWA|eth":{"n":18,"pos":11},"RWA|l2":{"n":3,"pos":1},"RWA|other":{"n":10,"pos":4},"RWA|sol":{"n":2,"pos":1},"Reserve Currency|eth":{"n":1,"pos":1},"Restaked BTC|eth":{"n":2,"pos":1},"Restaked BTC|other":{"n":1,"pos":0},"Restaking|eth":{"n":1,"pos":1},"Restaking|other":{"n":3,"pos":1},"Restaking|sol":{"n":2,"pos":2},"Risk Curators|eth":{"n":33,"pos":5},"Risk Curators|l2":{"n":3,"pos":0},"Risk Curators|other":{"n":2,"pos":0},"Risk Curators|sol":{"n":1,"pos":0},"Stablecoin Issuer|eth":{"n":1,"pos":1},"Stablecoin Wrapper|eth":{"n":2,"pos":0},"Staking Pool|eth":{"n":2,"pos":2},"Staking Pool|other":{"n":6,"pos":1},"Staking Pool|sol":{"n":3,"pos":2},"Synthetics|eth":{"n":2,"pos":2},"Synthetics|other":{"n":1,"pos":1},"Token Locker|eth":{"n":5,"pos":5},"Uncollateralized Lending|eth":{"n":1,"pos":0},"Yield Aggregator|eth":{"n":16,"pos":10},"Yield Aggregator|l2":{"n":1,"pos":1},"Yield Aggregator|other":{"n":4,"pos":2},"Yield Aggregator|sol":{"n":2,"pos":1},"Yield|eth":{"n":26,"pos":16},"Yield|l2":{"n":2,"pos":1},"Yield|other":{"n":8,"pos":5},"Yield|sol":{"n":3,"pos":1}},"terciles":[7.236349144035385,7.902100330005583]}}
];
