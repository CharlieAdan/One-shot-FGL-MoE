# Expert Report (TraceFix)

## Meta
- trace_dir: C:\Users\ThinkPad\Desktop\caseB\MOE_BASE_GHOST\datasets\raw_data\case_b_eval_cora_private_on_datahet_tracefix\matrix_trace_json
- init_source: client_after_receive_round_001.json
- trained_source: client_local_round_001.json
- num_clients: 6
- routing_signature_l2_mean: 0.396659
- routing_signature_l2_min: 0.226361
- routing_signature_l2_max: 0.599349

## Mean Expert Ability (Init)

| Expert | Community | Boundary | Heterophily | Feature | Dominant |
|---|---:|---:|---:|---:|---|
| E0 | 0.1269 | 0.1245 | 0.1427 | 0.1630 | Feature |
| E1 | 0.1535 | 0.1502 | 0.1660 | 0.1368 | Heterophily |
| E2 | 0.0555 | 0.0638 | 0.1223 | 0.1059 | Heterophily |
| E3 | 0.2998 | 0.2120 | 0.1668 | 0.1737 | Community |

## Mean Expert Ability (Trained)

| Expert | Community | Boundary | Heterophily | Feature | Dominant |
|---|---:|---:|---:|---:|---|
| E0 | 0.5033 | 0.4326 | 0.3659 | 0.3787 | Community |
| E1 | 0.3982 | 0.4314 | 0.3609 | 0.4037 | Boundary |
| E2 | 0.4424 | 0.3875 | 0.3114 | 0.3467 | Community |
| E3 | 0.4142 | 0.4060 | 0.3538 | 0.3552 | Community |

## Expert Ability Delta (Trained - Init)

| Expert | Community | Boundary | Heterophily | Feature | Dominant Change |
|---|---:|---:|---:|---:|---|
| E0 | +0.3764 | +0.3081 | +0.2232 | +0.2157 | Feature -> Community |
| E1 | +0.2448 | +0.2812 | +0.1949 | +0.2669 | Heterophily -> Boundary |
| E2 | +0.3869 | +0.3237 | +0.1891 | +0.2408 | Heterophily -> Community |
| E3 | +0.1144 | +0.1940 | +0.1870 | +0.1816 | same |

## Mean Router Preference (Init)

| Expert | Community | Boundary | Heterophily | Feature | Dominant |
|---|---:|---:|---:|---:|---|
| E0 | 0.3346 | 0.3169 | 0.3334 | 0.3252 | Community |
| E1 | 0.2092 | 0.2252 | 0.2043 | 0.2153 | Boundary |
| E2 | 0.2258 | 0.2250 | 0.2384 | 0.2471 | Feature |
| E3 | 0.2303 | 0.2329 | 0.2239 | 0.2125 | Boundary |

## Mean Router Preference (Trained)

| Expert | Community | Boundary | Heterophily | Feature | Dominant |
|---|---:|---:|---:|---:|---|
| E0 | 0.3546 | 0.3197 | 0.3642 | 0.3563 | Heterophily |
| E1 | 0.1771 | 0.1932 | 0.2047 | 0.2000 | Heterophily |
| E2 | 0.2922 | 0.2976 | 0.2620 | 0.2809 | Boundary |
| E3 | 0.1761 | 0.1895 | 0.1691 | 0.1628 | Boundary |

## Router Preference Delta (Trained - Init)

| Expert | Community | Boundary | Heterophily | Feature |
|---|---:|---:|---:|---:|
| E0 | +0.0200 | +0.0028 | +0.0308 | +0.0311 |
| E1 | -0.0321 | -0.0320 | +0.0004 | -0.0153 |
| E2 | +0.0663 | +0.0726 | +0.0235 | +0.0338 |
| E3 | -0.0542 | -0.0434 | -0.0548 | -0.0496 |

## Alignment Check (Ability vs Router, Trained)

| Expert | Ability Dominant | Router Dominant | Aligned |
|---|---|---|---|
| E0 | Community | Heterophily | no |
| E1 | Boundary | Heterophily | no |
| E2 | Community | Boundary | no |
| E3 | Community | Boundary | no |

## Plots

- preference_plots_tracefix/ability_init_preference.png
- preference_plots_tracefix/ability_trained_preference.png
- preference_plots_tracefix/router_init_preference.png
- preference_plots_tracefix/router_trained_preference.png
