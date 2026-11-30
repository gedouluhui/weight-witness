# Weight Witness：模型权重工件审计

[在线演示](https://gedouluhui.github.io/weight-witness/demo/) · [GitHub](https://github.com/gedouluhui/weight-witness) · [CI结果](https://github.com/gedouluhui/weight-witness/actions/workflows/ci.yml)

不加载模型、不依赖 PyTorch、不执行 pickle、不上传数据。检查本地 safetensors 的分片索引是否真的指向正确权重，并逐张量比较两个 checkpoint 的内容；重分片但权重相同不会被误报成模型变化。

这是实验性 v0.1.2 工具，不是模型质量评测器、来源认证器或安全保证。基础安装无第三方运行时依赖，可选 `[fast]` 额外安装 NumPy。英文 [README](README.md) 是完整使用与边界说明。

## 快速运行

```sh
git clone https://github.com/gedouluhui/weight-witness.git
cd weight-witness
python -m pip install .
# 可选 CPU 加速；auto 在可用时使用 NumPy，否则回退到纯 Python
python -m pip install '.[fast]'
python examples/make_demo.py --output artifacts/demo
python -m weight_witness diff artifacts/demo/base artifacts/demo/resharded
python -m weight_witness diff artifacts/demo/base artifacts/demo/candidate --json artifacts/diff.json --html artifacts/diff.html
```

第一条比较应相等，退出码 0；第二条包含真实合成权重变化，退出码 **1 是预期结果**。直接用浏览器打开 `artifacts/diff.html` 可搜索、筛选、展开证据。页面先显示汇总和“Review first”告警，再显示张量指纹；HTML 默认只展示优先级最高的 1,000 行，`--html-top-n N` 可调整，省略数量会明确标注，JSON/stdout 始终完整。示例全部为自制合成数据，未训练真实模型。重新生成时请选择新输出目录，脚本不覆盖既有目录。

`python -m weight_witness inspect artifacts/demo/broken` 演示各分片单独合法、但索引归属错误：退出码 2，不能冒充检查通过。

## 关键边界

- Python 3.10+，基础运行时仅标准库；`.[fast]` 可选安装 NumPy。尚未发布到 PyPI，不要按同名包盲装。
- `--backend auto|python|numpy` 选择数值后端；默认 auto，有 NumPy 时自动加速，无依赖时保留纯 Python 回退。两种后端覆盖 BF16、非有限数、首个最坏索引和 chunk 不变性。
- F32/F16/BF16 支持数值扫描；F64、整数、支持的 FP8 等仅比较原始字节，不证明数值健康。未知或 packed dtype 明确拒绝。
- 容差左边为基准：`abs(right-left) <= atol + rtol*abs(left)`。NaN/Inf 无论字节是否相同均不通过数值检查。
- `equal` 是权重载荷指纹一致；`close` 是数值在声明容差内，二者不混为一谈。dtype/shape 变化单列。
- 默认每头部/索引 16MiB，最多10万个张量、4096片、64维；默认1MiB分块。NumPy 使用固定 65,536 元素归约窗口，与 I/O chunk 大小无关。元数据和报告仍占内存，不能宣传无限规模或常量总内存；HTML 默认 top-N，JSON 不截断。
- 只核验显式索引引用的分片，不扫描整个模型目录。输入必须稳定；mtime等检查不能防御恶意并发修改。
- 报告不带绝对路径和元数据值，但张量名/分片名也可能敏感；HTML 只含 top-N 展示行，页面筛选不等于删除数据，JSON 可能包含完整清单，分享前自行检查。
- 不声称权重相同就意味着训练正确、LoRA合并正确、模型质量相同或来源可信。

## 验证

```sh
python -m unittest discover -s tests -v
python -m pip install numpy safetensors
python -m unittest discover -s tests -p test_oracle.py -v
```

第二组使用官方 safetensors 读写和 NumPy 数值作为独立参照。依赖缺失或 Windows 不允许创建 symlink 时，相关测试明确 skip，不能算作通过。发布时实测与未测项目见 [验证记录](docs/VERIFICATION.md)。

## 合成性能证据

[v3 基准 JSON](docs/benchmarks-v3.json) 记录了 Windows 11 AMD64、Intel64 Family 6 Model 154 Stepping 3、20 逻辑 CPU、34,121,420,800 字节内存、Python 3.12.3、NumPy 2.4.6 上的确定性 F32 自比较。每个规模使用一个新工作进程、一次计时、8MiB I/O 分块。

| 元素数 | 耗时 | 峰值 RSS | 吞吐（双流） |
|---:|---:|---:|---:|
| 1,000,000 | 0.182 s | 55.0 MiB | 11.02M 元素/s · 0.041 GiB/s |
| 100,000,000 | 3.938 s | 92.5 MiB | 50.79M 元素/s · 0.189 GiB/s |
| 1,000,000,000 | 59.159 s | 92.6 MiB | 33.81M 元素/s · 0.126 GiB/s |

安装 `.[fast]` 后复现：

```sh
python tools/benchmark_fast.py --sizes 1000000 100000000 1000000000 --repetitions 1 --output docs/benchmarks-v3.json
```

文件生成不计时；吞吐按比较读取的两个张量流计算。重复读取可能命中操作系统缓存，因此不是冷盘、GPU、真实模型或统计保证。峰值 RSS 包含 Python 和 NumPy。1M 的进程/导入开销占比更高，本机 1B 吞吐低于 100M。

MIT 许可。欢迎提交最小合成复现、测试和可解释修复；不要上传私有权重、凭据或未经授权的数据。项目使用 AI 辅助开发并经过独立代码审查，不夸大原创算法或外部用户数量。

## 快速开始与支持状态

### 问题
在不加载模型、不导入 PyTorch、不执行 pickle、不上传数据的情况下，审计 safetensors 分片归属并比较张量值。

### 安装
```sh
python -m pip install .
```

### 成功命令
```sh
python examples/make_demo.py --output artifacts/demo && weight-witness diff artifacts/demo/base artifacts/demo/resharded
```
预期：不同分片布局中的未变更张量比较为 equal；退出码 0。

### 故意失败命令
```sh
weight-witness diff artifacts/demo/base artifacts/demo/candidate --json artifacts/diff.json --html artifacts/diff.html
```
预期：真实权重变更被报告为 different；退出码 1。

### 证据与覆盖边界
证据包括结构解析器测试、真实 CLI 往返、输出别名保护、确定性报告、纯 Python/NumPy 在 BF16 与非有限数上的一致性、最坏索引并列、chunk 不变性、HTML 截断、可选官方 safetensors/NumPy oracle，以及已发布的 1M/100M/1B 合成基准。覆盖范围是文档化的 safetensors 类型/路径子集；不是模型质量、来源、恶意代码或安全判定。

### 支持状态
版本 0.1.2 是实验性版本，支持 Python 3.10+。基础安装无第三方运行时依赖，`.[fast]` 可选安装 NumPy。README 表明项目尚未发布到 PyPI。维护为尽力而为，不提供 SLA。

### 限制
扫描器仅支持文档化的 safetensors 类型和简单相对分片文件名。可选 NumPy 路径是 CPU 流式实现，不是 GPU 或冷盘保证；它不认证来源。HTML 默认为 top-N 而 JSON 完整；每个输出替换是原子的，但 JSON 与 HTML 不是一个文件系统事务。
