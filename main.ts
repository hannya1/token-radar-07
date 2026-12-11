// Round 7 entrypoint, written in Session A: refit, validate, bootstrap, then emit artifacts.
import * as fs from 'node:fs';
import * as path from 'node:path';
import {fileURLToPath} from 'node:url';
import {performance} from 'node:perf_hooks';
import {AS_OF, SIZE_CURVE, RECORDED_LOGITS, PEER_DEFINITION, FARM, TBILL_GAIN, featureNames,
  fitEnsemble, ensembleOdds, validate, sizeFit, curveUsd, percentile, median, shuffled,
  mulberry32, standardDeviation, farmPlan, stepText, buildPeer, peerCell, peerFeature, logOdds, token} from './lib/model.ts';
import type {Protocol, Logit} from './lib/model.ts';
import {buildDossier} from './vendor/makefun-board.ts';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const BOOTSTRAP_B = 200, BOOTSTRAP_SEED = 20261211, BOARD_COUNT = 198;
const excludedCategories = new Set(['Bridge', 'Canonical Bridge', 'Liquid Staking', 'CEX']);
const wrappedNames = ['wrapped', 'staked', 'wsteth', 'weeth', 'reth', 'cbeth', 'frxeth', 'steth'];
function eligible(p: Protocol): boolean {
  return p.symbol === null && !excludedCategories.has(p.category) && p.tvl_usd! > 0 &&
    !wrappedNames.some(word => p.name.toLowerCase().includes(word)) && !/v\d+\s*$/i.test(p.name);
}
function clean<T>(value: T): T {
  return JSON.parse(JSON.stringify(value).replace(/https?:\/\/[^\s"\\]+/g, '[source URL removed]'));
}
function agree(actual: any, recorded: any, label: string): void {
  if (typeof recorded === 'number') {
    if (!Number.isFinite(actual) || Math.abs(actual - recorded) > 0.01) throw Error(`Full-sample constant mismatch: ${label}`);
  } else if (recorded !== null && typeof recorded === 'object') {
    if (!actual || Object.keys(actual).length !== Object.keys(recorded).length) throw Error(`Constant shape mismatch: ${label}`);
    for (const key of Object.keys(recorded)) agree(actual[key], recorded[key], `${label}.${key}`);
  } else if (actual !== recorded) throw Error(`Constant mismatch: ${label}`);
}
function copyFiles(source: string, target: string, dashboard = false): string[] {
  if (!fs.existsSync(source)) return [];
  fs.mkdirSync(target, {recursive: true});
  const result: string[] = [];
  for (const entry of fs.readdirSync(source, {withFileTypes: true}).sort((a, b) => a.name < b.name ? -1 : a.name > b.name ? 1 : 0)) {
    if (entry.name.startsWith('.') || (dashboard && ['data.js', '00-model-evidence.md'].includes(entry.name))) continue;
    const src = path.join(source, entry.name), dst = path.join(target, entry.name);
    if (entry.isDirectory()) result.push(...copyFiles(src, dst, dashboard).map(name => `${entry.name}/${name}`));
    else if (entry.isFile()) {
      if (path.resolve(src) !== path.resolve(dst)) fs.copyFileSync(src, dst);
      result.push(entry.name);
    } else throw Error(`Artifact must be a regular file: ${src}`);
  }
  return result;
}
function rankBoard(protocols: Protocol[], models: Logit[], size: number[], watch: Set<string>) {
  const compare = (a: any, b: any) => b.implied - a.implied || (a.p.slug < b.p.slug ? -1 : a.p.slug > b.p.slug ? 1 : 0);
  const scores = protocols.map(p => {
    const curve = curveUsd(p.tvl_usd!, size), odds = ensembleOdds(models, p);
    return {p, curve, odds, implied: curve * odds};
  }).sort(compare);
  const chosen = scores.slice(0, BOARD_COUNT), present = new Set(chosen.map(s => s.p.slug));
  for (const item of scores) {
    if (!watch.has(item.p.slug) || present.has(item.p.slug)) continue;
    let replace = -1;
    for (let i = chosen.length - 1; i >= 0; i--) if (!watch.has(chosen[i].p.slug) && (replace < 0 || compare(chosen[replace], chosen[i]) < 0)) replace = i;
    if (replace < 0) throw Error('No room for mandatory watchlist');
    present.delete(chosen[replace].p.slug); chosen[replace] = item; present.add(item.p.slug);
  }
  return chosen.sort(compare);
}
function sizeTest(train: Protocol[], test: Protocol[]) {
  const ols = sizeFit(train), robust = sizeFit(train, true);
  const miss = (fit: number[]) => median(test.map(p => Math.exp(Math.abs(Math.log(p.mcap_usd!) - Math.log(curveUsd(p.tvl_usd!, fit))))));
  return {n_train: train.length, n_test: test.length, ols_median_miss_x: miss(ols), huber_median_miss_x: miss(robust),
    ratios: test.map(p => p.mcap_usd! / curveUsd(p.tvl_usd!, ols))};
}
function peerAudit(rows: Protocol[]) {
  const table = buildPeer(rows.slice(0, 600)), p = rows.slice(0, 600).find(p => token(p))!;
  const cell = peerCell(p), {n, pos} = table.cells[cell];
  const fullRate = (pos + 10 * table.global_rate) / (n + 10);
  const looRate = (pos - 1 + 10 * table.global_rate) / (n - 1 + 10);
  const full = peerFeature(p, table), loo = peerFeature(p, table, true);
  const unseen = peerFeature({...p, category: '__unseen__'}, table);
  if (Math.abs(full - logOdds(fullRate)) > 1e-12 || Math.abs(loo - logOdds(looRate)) > 1e-12 || Math.abs(unseen - logOdds(table.global_rate)) > 1e-12 || full === loo) throw Error('Peer LOO/unseen-cell audit failed');
  return {slug: p.slug, cell, n, pos, training_n: 600, training_positives: rows.slice(0, 600).reduce((s,p) => s+token(p),0),
    global_rate: table.global_rate, full_rate: fullRate, loo_rate: looRate, full_logit: full, loo_logit: loo, unseen_logit: unseen, passed: true};
}
function main() {
  const started = performance.now();
  const flag = process.argv.indexOf('--input');
  if (flag >= 0 && (!process.argv[flag + 1] || process.argv[flag + 1].startsWith('--'))) throw Error('--input requires a snapshot path');
  let input = flag >= 0 ? process.argv[flag + 1] : ['input/snapshot.json', path.join(ROOT, 'kit/token-radar-01-kit/input/snapshot.json')].find(p => fs.existsSync(p));
  if (!input || !fs.existsSync(input)) throw Error('Snapshot missing: use --input <file|directory>');
  if (fs.statSync(input).isDirectory()) input = path.join(input, 'snapshot.json');
  const snapshot = JSON.parse(fs.readFileSync(input, 'utf8'));
  const protocols: Protocol[] = snapshot.protocols, watch = new Set<string>(snapshot.watchlist);
  if (snapshot.as_of !== AS_OF || protocols.length !== 758 || watch.size !== 40) throw Error('Sealed snapshot universe/date mismatch');
  const candidates = protocols.filter(eligible), comps = protocols.filter(p => p.mcap_usd! > 0 && p.tvl_usd! > 0);
  if (comps.length !== 128 || [...watch].some(slug => !candidates.some(p => p.slug === slug))) throw Error('Invalid comps or ineligible watchlist');
  const models = fitEnsemble(protocols), size = sizeFit(comps);
  agree(models, RECORDED_LOGITS, 'logits'); agree(size, SIZE_CURVE, 'size');
  const cv = validate(protocols), h1 = validate(protocols, 20261114, true), h2 = validate(protocols, 7, true), h3 = validate(protocols, 123, true);
  for (const [name, actual, brier, auc] of [['CV', cv, .1858, .7901], ['H1', h1, .1775, .8132], ['H2', h2, .1926, .7768], ['H3', h3, .1837, .7986]] as const) {
    if (Math.abs(actual.brier - brier) > .001 || Math.abs(actual.auc - auc) > .002) throw Error(`${name} validation discrepancy: ${JSON.stringify(actual)}`);
  }
  const control = {cv: validate(protocols, 11, false, null, false), h1: validate(protocols, 20261114, true, null, false), h2: validate(protocols, 7, true, null, false)};
  if (cv.brier >= control.cv.brier || h1.brier >= control.h1.brier || h2.brier > control.h2.brier) throw Error('Peer ensemble failed round-6 comparison');
  // Historical grids deliberately omit peer: their role was choosing the original penalties.
  const gridA = [1, 2, 3, 5, 8].flatMap(category => [.5, 1, 2].map(feature => ({category, feature, ...validate(protocols, 11, false, false, false, feature, category)})));
  const gridB = [1, 2, 5].map(feature => {
    const seeds = [11, 23, 42].map(seed => ({seed, ...validate(protocols, seed, false, true, false, feature, 2)}));
    return {category: 2, feature, seeds, mean_brier: seeds.reduce((s,r) => s+r.brier,0)/3, mean_auc: seeds.reduce((s,r) => s+r.auc,0)/3};
  });
  const peerGridB = [1, 2, 5].map(feature => ({category: 2, feature, ...validate(protocols, 11, false, true, true, feature, 2)}));
  const audit = peerAudit(protocols);
  const byTvl = [...comps].sort((a,b) => a.tvl_usd! - b.tvl_usd! || a.slug.localeCompare(b.slug));
  const first = sizeTest(byTvl.filter((_,i) => i % 5 !== 4), byTvl.filter((_,i) => i % 5 === 4));
  const randomComps = shuffled(comps, 20261114), cut = Math.floor(comps.length * .8);
  const second = sizeTest(randomComps.slice(0,cut), randomComps.slice(cut));
  const low = percentile(first.ratios,25), high = percentile(first.ratios,75), coverage = first.ratios.filter(v => v >= low && v <= high).length / first.ratios.length;
  const ranked = rankBoard(candidates, models, size, watch);
  const draws = new Map(candidates.map(p => [p.slug, {ranks: [] as number[], values: [] as number[]}]));
  const weights: number[][][] = [[], []], rng = mulberry32(BOOTSTRAP_SEED);
  const resample = <T,>(items: T[]) => items.map(() => items[Math.floor(rng() * items.length)]);
  const bootStart = performance.now();
  for (let b = 0; b < BOOTSTRAP_B; b++) {
    const fitted = fitEnsemble(resample(protocols)), curve = sizeFit(resample(comps));
    fitted.forEach((m,i) => weights[i].push(m.weights));
    const ranks = new Map(rankBoard(candidates, fitted, curve, watch).map((r,i) => [r.p.slug, i+1]));
    for (const p of candidates) {
      const draw = draws.get(p.slug)!;
      draw.ranks.push(ranks.get(p.slug) ?? 199); draw.values.push(curveUsd(p.tvl_usd!, curve) * ensembleOdds(fitted,p));
    }
  }
  const bootSeconds = (performance.now() - bootStart) / 1000;
  const weightSEs = models.map((m,i) => {
    const all = ['intercept', ...featureNames(m.chain)].map((name,j) => ({name, weight: m.weights[j], se: standardDeviation(weights[i].map(w => w[j]))}));
    return {component: i ? 'B' : 'A', all, intercept_and_top_features: [all[0], ...all.slice(1).sort((a,b) => Math.abs(b.weight)-Math.abs(a.weight)).slice(0,5)]};
  });
  const rows = ranked.map((item,i) => {
    const {p,curve,odds,implied} = item, draw = draws.get(p.slug)!;
    const plan = farmPlan(p.name, p.chains[0] ?? 'its supported chain', p.category, implied);
    return {rank: i+1, slug:p.slug, name:p.name, category:p.category, chains:p.chains, tvl_usd:p.tvl_usd,
      change_7d:p.change_7d, listed_at:p.listed_at, curve_usd:Math.round(curve), odds, implied_value_usd:Math.round(implied),
      implied_low_usd:Math.round(implied*low), implied_high_usd:Math.round(implied*high), rank_low:percentile(draw.ranks,10), rank_high:percentile(draw.ranks,90),
      implied_p10_usd:Math.round(percentile(draw.values,10)), implied_p90_usd:Math.round(percentile(draw.values,90)),
      verdict:plan.verdict, drop_usd:plan.dropUsd, net_usd:plan.netUsd, net_per_hour_usd:plan.netPerHourUsd, farm_steps:plan.steps.map(stepText)};
  });
  const verdicts = {FARM:0, MARGINAL:0, SKIP:0};
  rows.forEach(row => verdicts[row.verdict]++);
  const tokenBearing = protocols.reduce((s,p) => s+token(p),0);
  const accounting = {total_protocols:758, ranked:rows.length, set_aside:758-tokenBearing-rows.length, token_bearing:tokenBearing,
    no_token:758-tokenBearing, eligible:candidates.length, watchlist_total:40, watchlist_in_board:rows.filter(r => watch.has(r.slug)).length};
  if (rows.length !== 198 || accounting.watchlist_in_board !== 40 || rows.some((r,i) => r.rank !== i+1 || (i>0 && r.implied_value_usd>rows[i-1].implied_value_usd))) throw Error('Board rank/coverage invariant failed');
  const board = clean({title:'Launch Aperture v3', model:'peer-odds-ensemble-7', as_of:AS_OF, source:snapshot.source, count:rows.length,
    watchlist_total:40, watchlist_in_board:accounting.watchlist_in_board, totals:{tvl_usd:rows.reduce((s,r) => s+r.tvl_usd!,0), implied_value_usd:rows.reduce((s,r) => s+r.implied_value_usd,0)}, verdicts, rows});
  const dossier = clean({title:'Launch Aperture v3 — runtime model evidence', as_of:AS_OF, source:snapshot.source, accounting,
    size_curve:{form:'ln(mcap) = intercept + slope * ln(TVL)', intercept:size[0], slope:size[1], n_comps:128, filter:'mcap_usd > 0 AND tvl_usd > 0',
      held_out:{method:'TVL ascending, every fifth index 4 held out', ...first, ratio_p25:low, ratio_p75:high, coverage_p25_p75:coverage,
        second_split:{method:'80/20 mulberry32 seed 20261114', ...second}},
      walk_forward:{source:'experiments/exp7b.mjs; fixed log10-residual Huber deltas, distinct from MAD Huber above', ols_median_miss_x:2.69, huber_d05:2.70, huber_d10:2.84,
        random_cv:{ols:3.65,huber_d05:3.63,huber_d10:3.65}},
      decision:'Huber wins neither of the two runtime splits nor walk-forward; random-CV d0.5 has a small gain. Keep OLS.'},
    odds:{form:'0.5 * sigmoid(A) + 0.5 * sigmoid(B); outcome: symbol != null', components:models.map((m,i) => ({name:i?'B':'A', features:featureNames(m.chain), ...m})),
      peer:{...PEER_DEFINITION, audit}, preprocessing:'Training-only means, population scales, categories and peer context in every split/resample. Missing date = 1 year; 365.25 days/year. No mcap/gecko/symbol predictors.',
      fitting:'Newton/IRLS max 60; max absolute delta < 1e-8; global intercept starts at training base-rate log-odds; unseen category intercept 0.',
      validation:{method:'Average the two components on the same held-out rows before scoring; all preprocessing inside training.',
        cv:{method:'5-fold seed 11 (design headline 0.1858 is the three-seed mean)',...cv}, h1:{method:'80/20 seed 20261114',...h1},
        h2:{method:'80/20 seed 7',...h2}, h3:{method:'80/20 seed 123',...h3}, round6_runtime:control, targets:{brier_max:.175,auc_min:.80}},
      penalty_grid:{A:{method:'Round-5 base-5 WITHOUT peer; recomputed seed-11 CV; selected feature 2/category 2',cells:gridA},
        B:{method:'Component B WITHOUT peer; recomputed CV seeds 11/23/42; selected feature 2/category 2 preserved',cells:gridB, supplied_approximate_briers:[.1885,.1877,.1880], discrepancy:'Supplied approximate grid is not reproduced; measured means are about .1879/.1877/.1874. No tuning change inferred.'}, B_with_peer:{method:'Current component B only; not ensemble validation',cells:peerGridB}},
      peer_ablation:{source:'experiments/exp7.mjs + exp7b.mjs (365 days/year)', without_peer:{cv:.1876,h1:.1813,h2:.1930}, with_peer:{cv:.1858,h1:.1775,h2:.1926},
        paired_holdouts:{wins:8,total:8,mean_brier_gain:.0024,worst_gain:.0003,seeds:[7,123,20261114,5,99,2026,555,31337]}}},
    bootstrap:{B:BOOTSTRAP_B,seed:BOOTSTRAP_SEED,method:'Independently resample 758 protocols and 128 comps with replacement. Rebuild peer tables and LOO train features; refit both logits and OLS. Re-rank top 198 with watchlist guarantee; absent rank = 199. Linear-interpolated P10/P90; sample SD across weights.',weight_SEs:weightSEs},
    farm:{...FARM,drop_formula:'implied_value_usd * 0.075 / 2000',verdict_rule:'FARM net/h >= 100; MARGINAL >= 0; else SKIP',verdicts,
      tbill_gain_usd:TBILL_GAIN,tbill_formula:'100 * (1.05 ** (12/52) - 1)',comparison:'Compare net after gas against T-bill gain over the same 12 weeks; principal returned only under scenario assumptions.',
      plan_totals:{gas_usd:28,minutes:135,transactions:farmPlan('Example','Ethereum','Dexs',0).txCount}},
    range:{low_factor:low,high_factor:high,note:'Descriptive P25/P75 actual-to-predicted ratios on first split residuals; coverage is measured on those same residuals.'},
    term_selection:termSelection(),top:rows.slice(0,10).map(r => ({rank:r.rank,slug:r.slug,name:r.name,category:r.category,odds:r.odds,implied_value_usd:r.implied_value_usd,verdict:r.verdict,net_per_hour_usd:r.net_per_hour_usd,rank_low:r.rank_low,rank_high:r.rank_high})),
    method_notes:[
      'Outcome is current token presence, not a future launch, timing or airdrop probability.',
      'CV targets Brier <= 0.175 and AUC >= 0.80 are missed. Peer ensemble beats round 6, but top-10 claimed 0.159–0.172 Brier is not reproducible here with honest validation; source is withheld.',
      'Eight of eight paired holdout wins are experiment evidence for the gain; H2 improvement is thin, about 0.0004. This is model selection evidence, not untouched prospective confirmation.',
      'Design headline CV is a three-seed mean; runtime CV uses seed 11. Experiments used 365 days/year; this implementation follows the required 365.25.',
      'Bootstrap ranges measure refitting sensitivity conditional on this snapshot and assumptions, not launch uncertainty.',
      'Farm plans are hypothetical category-specific scenarios; verify supported actions, slashing, liquidation, lockups, fees and eligibility. No drop is guaranteed.',
      'Equal distribution of 7.5% among 2000 farmers and return of the $100 principal are assumptions; net excludes principal loss, price moves, work opportunity cost and additional trading fees.',
    ]});
  const out = path.resolve(process.env.MAKEFUN_OUTPUT_DIR ?? ROOT);
  fs.mkdirSync(out,{recursive:true});
  fs.writeFileSync(path.join(out,'board.json'),JSON.stringify(board)+'\n');
  copyFiles(path.join(ROOT,'dashboard'),path.join(out,'dashboard'),true);
  const shots = copyFiles(path.join(ROOT,'screenshots'),path.join(out,'screenshots')).filter(name => /\.(png|jpe?g)$/i.test(name));
  if (shots.length < 3) throw Error(`Session B must add screenshots/: found ${shots.length} images; at least 3 real screenshots (board, detail, filtered view) required.`);
  fs.mkdirSync(path.join(out,'dashboard'),{recursive:true});
  const writeFresh = (name: string, content: string) => {
    const filename = path.join(out,'dashboard',name);
    if (fs.existsSync(filename)) fs.unlinkSync(filename);
    fs.writeFileSync(filename,content);
  };
  writeFresh('00-model-evidence.md','# Runtime model evidence\n\n'+JSON.stringify(dossier)+'\n');
  const data = {...board,dossier,comps:comps.map(p => ({slug:p.slug,name:p.name,category:p.category,tvl_usd:p.tvl_usd,mcap_usd:p.mcap_usd})),watchlist:[...watch].sort()};
  writeFresh('data.js','window.LAUNCH_APERTURE_DATA = '+JSON.stringify(data).replace(/</g,'\\u003c')+';\n');
  fs.writeFileSync(path.join(out,'dossier.json'),buildDossier(out,{text_max_bytes:65536,screenshots:{max:4,max_bytes:524288},dashboard:{max_files:400,max_bytes:4194304}}));
  console.log(`rows ${rows.length}; watchlist ${accounting.watchlist_in_board}/40; accounting 758 = ${rows.length} ranked + ${accounting.set_aside} set-aside + ${tokenBearing} token-bearing`);
  console.log(`size curve intercept ${size[0]}; slope ${size[1]}; comps ${comps.length}`);
  console.log(`size every-fifth OLS ${first.ols_median_miss_x}x / Huber ${first.huber_median_miss_x}x; 80/20 OLS ${second.ols_median_miss_x}x / Huber ${second.huber_median_miss_x}x; ratios ${low}–${high}; coverage ${coverage}`);
  for (const [label,result] of [['CV',cv],['H1',h1],['H2',h2],['H3',h3]] as const) console.log(`odds ${label} Brier ${result.brier}; AUC ${result.auc}; constant Brier ${result.constant_baseline_brier}; constant AUC 0.5`);
  console.log(`peer audit ${JSON.stringify(audit)}`);
  console.log(`bootstrap B ${BOOTSTRAP_B}; seed ${BOOTSTRAP_SEED}; runtime ${bootSeconds.toFixed(3)} s; total runtime ${((performance.now()-started)/1000).toFixed(3)} s`);
  console.log(`verdicts ${JSON.stringify(verdicts)}`);
  console.log(`top 5 ${JSON.stringify(rows.slice(0,5).map(r => ({rank:r.rank,name:r.name,implied_value_usd:r.implied_value_usd,verdict:r.verdict})))}`);
  console.log(`files written: ${out}/board.json; ${out}/dashboard/ (fresh data.js and 00-model-evidence.md); ${out}/screenshots/ (${shots.length} images); ${out}/dossier.json (last)`);
}
function termSelection() {
  const unavailable = 'Not separately reported in the supplied experiment evidence; no second result inferred.';
  const table: {term:string;decision:string;evidence:string;two_held_out_tests:string}[] = [];
  const add = (term:string, decision:string, evidence:string, tests = unavailable) => table.push({term,decision,evidence,two_held_out_tests:tests});
  add('log10 TVL','KEPT (base 5)','Core predictor; joint base model evaluated on CV/H1/H2.','Joint base5 H1 0.1815/0.8074; H2 0.1958/0.7756; no isolated TVL ablation supplied.');
  add('log1p age','KEPT (base 5)','Core predictor; missing age = 1 year.','Joint base5 H1 0.1815/0.8074; H2 0.1958/0.7756; no isolated age ablation supplied.');
  add('log1p chain count','KEPT (base 5)','Dropping it: CV Brier 0.1893; H1 0.1834 (worse).');
  add('7d change clipped +/-0.5','KEPT (base 5)','Dropping it: CV 0.1880; H1 0.1819 (worse).');
  add('missing-date flag','KEPT (base 5)','Dropping it: CV 0.1981; H1 0.2001 (much worse).');
  add('Peer category x chainGroup, k=10, LOO','KEPT','CV 0.1876 -> 0.1858; 8/8 paired holdouts won, mean gain 0.0024, worst 0.0003.','H1 0.1813 -> 0.1775; H2 0.1930 -> 0.1926.');
  add('Chain identity: 10 features','KEPT','Round-6 3-seed CV 0.1908 -> 0.1876.','H1 0.1813/0.8069 vs base 0.1815/0.8074; H2 0.1930/0.7754 vs base 0.1958/0.7756.');
  for (const [term,evidence] of [
    ['Peer cell category x size','CV 0.1878; H1 0.1815, no gain.'],
    ['Peer cell chain-only','CV 0.1888; H1 0.1817, worse.'],
    ['Peer cell category x chain x size','CV 0.1871; H1 0.1803, worse than chosen cell.'],
    ['Direct peer-rate blend 85/15','CV Brier 0.1879, worse.'],
    ['Direct peer-rate blend 70/30','CV Brier 0.1896, worse.'],
    ['Shrinkage k=4','CV 0.1868; H1 0.1800, worse than k=10.'],
    ['Shrinkage k=20','CV 0.1865; H1 0.1791, worse than k=10.'],
    ['Ensemble weight 40/60','Mixed; H1 0.1819 worse; retain 50/50.'],
    ['Ensemble weight 60/40','Mixed; retain 50/50.'],
    ['logTVL x chain interactions','CV 0.1879; H1 0.1817, no gain.'],
    ['Absolute 7d-change volatility','No gain over base 5 (exp2).'],
    ['logTVL x log1p(age)','No gain over base 5 (exp2).'],
    ['logTVL minus category median logTVL','No gain over base 5 (exp2).'],
    ['Category-only peer rate','No gain over base 5 (exp2).'],
    ['Name tokens swap/dao/finance/...','CV Brier 0.1939, worse (exp4).'],
    ['Isotonic calibration','CV Brier 0.1956, worse (exp4).'],
    ['GBM','CV Brier 0.2017, worse (exp3).'],
    ['Random forest','CV Brier 0.2001, worse (exp3).'],
    ['kNN','CV Brier 0.2009, worse (exp3).'],
    ['Size category intercepts','Random CV median miss 3.89x vs OLS 3.65x (exp5b).'],
    ['Extra size terms age/chains/change','Random CV median miss 3.67x vs OLS 3.65x (exp5b).'],
  ]) add(term,'DROPPED',evidence);
  add('Huber size curve','DROPPED (tie)','Walk-forward 2.70x vs OLS 2.69x; random CV 3.63x vs 3.65x. Keep OLS.','Runtime every-fifth and seeded 80/20 results reported in size_curve. Huber wins neither; MAD tuning 1.345 differs from experiment fixed delta.');
  return table;
}
main();
