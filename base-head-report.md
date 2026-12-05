# Exact committed base/head comparison

Same physical H200 GPUs4,6, unmodified commits,16K combined mode,3x12 requests per revision; all matched fields and native source checks retained in JSON. These two deployments contribute72 additional timed requests. Their absolute values are separate from the production configuration matrix on GPUs0/1.

| Runtime | Requests | Hot TTFT | Overflow TTFT | Mean TTFT | Audio TTFP | E2E | Joint restore |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base3c6b9bd6 | 36 | 116.87 | 648.83 | 382.85 | 669.02 | 942.89 | 515.28 |
| Headfbe864bf | 36 | 112.93 | 400.49 | 256.71 | 536.13 | 806.50 | 272.36 |

Committed stack overflow TTFT reduction: 38.28%; joint-restore reduction: 47.14%.

Scope: representative combined16K existing-path attribution. Individual optimization percentages remain diagnostic-only; other lengths/modes are compared with local on the measured head. Single deployments on a shared host do not prove universal latency nonregression.
