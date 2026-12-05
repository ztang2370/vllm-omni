# PR #10491：缓存恢复慢于重算的根因诊断

已证实的主要原因是：本机 Mooncake 的 KV 和 HS 读取共用一个本地拷贝线程。原生 KV 加载把完整前缀一次提交，HS 则每次只取 16 MiB；HS 处理完一批再取下一批时，会排在长 KV 拷贝之后，导致 CPU 校验、解码不能充分与 GPU KV 拷贝重叠。除此之外，每个前缀仍有完整 HS 校验、反序列化、拼接，以及组合模式必需的本地 HS 池导入成本。

这里 local 的 KV 在 GPU 上，配套 HS 镜像在 CPU 内存。16K 完整缓存前缀有 16,400 tokens、1,025 个块。每次外部恢复约读取 1,537.5 MiB KV 和 128.125 MiB HS 张量，另有对象头及完成记录。

## 因果链和所有者

1. 调度器确认完整 KV、HS 对象及完成记录存在，分配目标 GPU KV 块。
2. `OmniMooncakeStoreConnector.start_load_kv` 把 HS 读取交给独立 Python 读线程，再调用原生 KV 加载器。
3. 原生加载器把整个前缀的 KV 地址作为一大批调用 `batch_get_into_multi_buffers`。HS 线程调用 `get_batch`，每批最多 16 MiB。
4. 本机 embedded TCP 配置自动选择本地 memcpy 快路。Mooncake 0.3.14 的 `MemcpyWorkerPool` 只有一个工作线程，CPU→GPU KV 拷贝和 CPU→CPU HS 拷贝进入同一 FIFO 队列。Python 层有两个线程，并不意味着底层拷贝有两个执行者。
5. HS 后续批次等待 KV，随后逐块 SHA-256 校验、验证 safetensors 头、分配/解码两个张量，再拼成完整前缀。
6. 组合模式还必须把这些 CPU 张量写入 `PrefixBlockPool`，保证之后 GPU KV 的 local 命中有配套 HS；导入完成后才能报告联合恢复成功。
7. Thinker 继续计算未缓存后缀，并把后续语音生成阶段 Talker 所需的输入 embedding 和指定层 hidden state 交付给它。

[Mooncake 0.3.14 固定提交源码](https://github.com/kvcache-ai/Mooncake/blob/e1ea5d31bb5e46ff2df9f90e7c2fbaf52fcdee8c/mooncake-store/src/transfer_task.cpp#L679) 定义了单线程 memcpy 池、FIFO 提交和 CPU/GPU 拷贝分支。实际运行日志含 `MC_STORE_MEMCPY not set, auto-detected: TCP-only environment, memcpy enabled`，源码行号也与该版本一致。原生栈同时捕获到 `RealClient::batch_get_buffer`、`RealClient::batch_get_into_multi_buffers` → `Client::BatchGet` → `TransferFuture::wait` → `MemcpyOperationState::wait_for_completion`。这是本机实际 memcpy 路径证据，并非网络带宽测试。

## 决定性的单变量服务对照

同一个 16K BLNHC 组合缓存服务，交替执行整批/64块/整批/64块，每阶段三轮，每轮 H,D1,H,D2,...,H,D6 共 12 请求。每阶段计时前先执行一个完整序列并排空遥测，固定缓存驻留状态。计时使用仓库原始请求函数，无额外逐段计时和原生采样。

唯一变量是原生 KV 读取一次包含的块数：整批 1,025 块、约 1.5 GiB，或每批 64 块、约 96 MiB。所有 HS 16 MiB 读取、SHA-256、安全头校验、解码和本地导入均保留。拆批保持原始 keys、目标地址、长度和返回状态顺序。它是诊断用临时绑定包装，并非已提交的生产修复。

每种方式 72 个计时请求，总计 **144/144 成功**。每个请求生成 32 text tokens，均有非零音频。每轮准确有 98,400 local hit tokens 和 98,400 external restored tokens；6 次成功联合恢复、6,150 个实际恢复块，无失败状态。所有输入 JSONL 哈希相同，所有轮次对应的 12 段生成文本均与首轮完全一致；本轮未验证音频逐字节或全部 logits 等价性。

下表单位 ms，均值，越低越好。内部计时间隔重叠，不能相加。

| 指标 | KV 整批读取 | KV 每批 64 块 |
| --- | ---: | ---: |
| 热请求 TTFT | 106.61 | 107.73 |
| 溢出请求 TTFT | 599.88 | 482.94 |
| 全部请求 TTFT | 353.24 | 295.33 |
| 首个音频包 | 627.75 | 571.89 |
| 端到端延迟 | 895.83 | 840.43 |
| 原生 KV 读取 | 192.79 | 213.32 |
| HS 读取、校验及拼接 | 420.38 | 302.82 |
| 联合恢复完成 | 479.18 | 361.97 |

溢出请求 TTFT 降低 **19.49%**，混合请求均值降低 **16.39%**。KV 读取计时本身增加，但 HS 读取及联合恢复明显下降，首 token 延迟下降幅度与联合恢复下降幅度基本相同。这支持“减少排队、增加 CPU HS 处理与 KV 拷贝的重叠”为因果机制，而非少读数据或绕过校验。

| 顺序 | 全部 TTFT | 热 TTFT | 溢出 TTFT |
| --- | ---: | ---: | ---: |
| kv-all-1 | 352.64 | 106.16 | 599.13 |
| kv64-1 | 296.80 | 108.49 | 485.12 |
| kv-all-2 | 353.85 | 107.07 | 600.62 |
| kv64-2 | 293.86 | 106.98 | 480.75 |

同一实例的回切能重复恢复慢状态，再次拆批也重复恢复快状态；热请求变化很小。这是同一部署内的描述性重复，不是多次独立部署的置信区间。本次没有新部署同轮 local-only 基线，因此不将本次拆批绝对延迟与之前长度扫描的 local 数字相减来宣称净收益。主问题“原恢复路径为何变慢”的因果证据成立，修复后的全配置净收益仍需独立验证。

## 分段测量：HS 并非单纯的内存读取

另一服务使用只限缓存模块的临时边界计时，关联原始三轮中的 18 次完整外部读取：

| 阶段 | 均值 ms | 含义 |
| --- | ---: | --- |
| HS 总 wall time | 443.53 | 从读线程开始到校验、拼接完成 |
| HS 读线程 CPU time | 224.97 | 包含该线程实际执行的工作 |
| Store get wall time | 216.82 | 包含底层队列等待和读取/bytes 构造 |
| Store get CPU time | 24.83 | 等待没有对应的 CPU 执行增长 |
| SHA-256 CPU time | 97.87 | 1,025 个 HS 对象完整性校验 |
| safetensors 解码 CPU time | 44.39 | 1,025 个对象，保留身份和布局校验 |
| 两个张量拼接 CPU time | 46.03 | 形成 Talker 需要的完整捕获行 |
| 导入本地 HS 池 wall time | 58.65 | 恢复完成通知之前的必需成本 |

计时服务与无逐段计时服务是独立部署，不能将它们的各段数字拼成一条请求的完整预算。原始长度实验的 16K BLNHC 溢出请求为 local 537.09ms、组合 731.54ms；组合仅联合恢复本身就有 537.11ms，后续仍有查找、继续执行、输出物化和交付。`hs_get` 含等待 KV 拷贝的时间，不能直接解释为纯 HS 带宽或 CPU 解码性能。改变 KV 布局时 HS 指标也下降，与共用队列的机制一致。

## 最小真实 Store 复现与被否定的尝试

微基准不加载模型，使用相同原生 Store API、1,025 个 1.5MiB KV 对象、1,025 个有效 HS safetensors 对象、GPU 目标缓冲，以及原样 `_read_hs_blocks`。每种测量保留全部校验，读取结果检查尺寸和原生状态；KV 每块首尾检查实际被写入。五次重复的均值：KV 单独约 244ms，HS 单独约 239ms，同时读约 446ms，顺序读约 438ms。Python 心跳在原分批下持续运行，未见与整段 KV 拷贝等长的 GIL 停顿。安装版本源码也明确在两个读取接口中释放 GIL。

把真实 HS bytes 保存在内存后重放，保留全部 SHA-256、头校验、解码、拼接，仍约 194ms。这证明 Store 等待之外还有显著 CPU 数据处理成本。

只增大 HS 批次不是可靠修复：微基准中若人为给 HS 3ms 提交提前量，大批次约 268ms、原分批约 409ms；不保证提前提交时，大批次反而约 460ms。完整服务的交替测试也未获得改善，大批次的解码/拼接 CPU 成本上升，且仍有队列等待。这组 144 请求全部完成，但其首个计时轮因之前的冷来源探针让一个 D1 前缀留在本地，外部读取为 5 次；该轮不作为严格同源性能比较。最终 KV 拆批实验在每阶段补充完整未计时预跑，12 个计时轮均核实为 6 次外部恢复。

原生 py-spy 采样用于调用路径确认，采样落后并有一次 unwind 错误，明显扰动请求延迟；`native-profile` 的 24 个请求全部成功，但不用于性能结论或采样百分比估计。

## 配置、源码与归档

- vLLM-Omni source：`3c6b9bd6fc9c75cbea236d9f1543c2169a56dc72`，工作树 `/tmp/pr10491-progress-20261128`，使用其独立 uv 环境。
- vLLM 0.34.0（62d4bc3c7）、PyTorch 2.14.0+cu130、transformers 5.22.2、Mooncake CUDA13 0.3.14；模型为 Qwen3-Omni-30B-A3B-Instruct，revision 26291f793822fb6be9555850f06dfe95f2d7e695。
- 两张用户确认的 H200（显示 L20X），物理 GPU 0、3，同一有效 gpu run 预约；Thinker TP1，BLNHC，仅并发1、热/溢出各半。
- GPU KV 4,096 块，每块16tokens；Store32GB、transfer buffer4GB、HS staging1GiB；prefill budget2048，text32、Talker输出上限48，正常非 batch-invariant 内核。
- 已逐项比较原实验和本次 manifest：源码、依赖清单、模型元数据/权重文件信息、GPU环境、布局和参数相同。跨部署绝对延迟存在变化，因果结论采用同一实例上的交替对照。
- 生产源码无改动；所有观察钩子、Store 绑定包装和控制文件只用于本目录的诊断进程。

关键源码：`connector.py:684`（HS读），`:733`（双路发起），`:771`（等待双方完成及本地提升），`thinker_captures.py:109`（对象验证/解码），`core/prefix_cache/manager.py:472`（导入本地池），`core/prefix_cache/block_pool.py`（CPU镜像）；原生 vLLM `mooncake/store/worker.py:1293`（完整 KV 批次）。Mooncake 的 v0.3.14 固定提交与下载文件 SHA 记录在 source-provenance.json。

`validated-summary.json` 和 `analyze_rootcause.py` 是最终核对入口；`kv-all-*`、`kv64-*` 为无逐段计时 A/B；`trace` 为边界计时；`native-profile.txt` 为原生栈；`store-micro*` 为最小复现。完整模型/master/client 日志、JSONL、结果及每轮前后原生遥测均保留。

计时钩子首次启动时曾包到全局 `torch.cat`，在正式计时前已停止并归档为 observer-startup-interrupted，随后改成缓存模块局部代理。未观察到实际编译异常，没有计时请求。两轮微基准一度共用输出目录，全部计时样本从完整 controller.log 恢复并分开保存；第一轮 master 日志被覆盖，此事实记于 output-path-recovery.json。微基准 GPU 缓冲在无逐段计时服务预热前已释放。没有其他用户实验被取消。

## 修复责任和范围

优先在原生 KV 加载/传输层限制单批占用或改善共享拷贝队列的公平性，恢复 HS CPU 处理与 KV 拷贝的重叠。诊断用每64块分批证明了这个方向，但生产实现应按字节预算和对象布局设计，并验证并发、失败、取消和预占下的目标块生命周期。

HS 每块对象的完整性校验、解码和内存复制仍有独立成本，需要另行优化；本地导入也必须保持 KV/HS 一致性的约束。当前证据不支持仅放大 HS get 批次就能解决，也不支持把 H200/Blackwell 差异直接归因于 GPU 型号。

完成状态：全部诊断服务和客户端正常退出，gpu run 控制器正常退出并自动释放预约；见 status.json 与 reservation-release.json。
