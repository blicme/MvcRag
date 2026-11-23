---
title: "LangGraph 与 Agent 编排"
source_file: "zero2Agent-绿皮书-Agent面试800问.pdf"
source_chapters:
  - "第2章 架构选型：ReAct、Plan-and-Execute 与 ToT 怎么选"
  - "第7章 多智能体协作：角色分工、通信机制与冲突仲裁"
  - "第8章 工程化踩坑：死循环、状态丢失与成本控制"
  - "第16章 概念考察：Harness Engineering、Context Engineering 与前沿范式"
topics:
  - "LangChain"
  - "LangGraph"
  - "状态机"
  - "Checkpoint"
  - "Middleware"
  - "Harness Engineering"
chunk_count: 12
generated: "2026-11-23"
---

# LangGraph 与 Agent 编排

> 本文件由《zero2Agent-绿皮书-Agent面试800问.pdf》提炼而成。每个 `##` 小节为一个独立文本块（chunk），块内第一行是来源元数据，可直接用于 RAG 检索与引用溯源。

## LANGGRAPH-01 · LangChain 和 LangGraph 有什么区别？分别适合什么场景？

> **来源元数据** · 文件：`zero2Agent-绿皮书-Agent面试800问.pdf` · 章节：第2章 架构选型：ReAct、Plan-and-Execute 与 ToT 怎么选 · 页码：p52-53 · chunk_id：`LANGGRAPH-01`

**问题**：LangChain 和 LangGraph 有什么区别？分别适合什么场景？

**答案**：

两者都是 LangChain 团队的产品，但解决的问题层次不同。

**LangChain：链式编排框架**

核心抽象是 **Chain**——把 Prompt、模型调用、输出解析串成一条线性管线。适合流程固定的 LLM 应用，比如“输入 → 检索 → 生成 → 输出”这种 DAG 结构。

- 优势：上手快，生态丰富（文档加载器、向量数据库集成、Tool 抽象）。
- 劣势：链式抽象不支持循环和条件分支——而 Agent 的核心特征就是“根据结果决定下一步”，这需要循环。

**LangGraph：有状态图执行框架**

核心抽象是 **Graph**——用节点（Node）和边（Edge）定义执行流程，支持条件分支、循环、并行。每个节点可以读写一个共享的 State 对象。

```text
LangChain：A → B → C（线性管线）
LangGraph：A → B → C（可以从 C 跳回 A，或者 B 分叉成 B1/B2 并行）
```

适合需要复杂控制流的 Agent——多轮工具调用、条件分支、人工介入（Human-in-the-Loop）、检查点恢复。

**选型建议**：

| 场景 | 选择 | 原因 |
|---|---|---|
| 简单 RAG 管线 | LangChain | 线性流程，不需要循环 |
| 单步工具调用 | LangChain | 不需要复杂控制流 |
| 多轮 Agent 交互 | LangGraph | 需要循环和状态管理 |
| 多 Agent 协作 | LangGraph | 需要图结构编排 |
| 需要断点恢复 | LangGraph | 内置 Checkpoint 机制 |

**行业趋势**：LangChain 团队自己也在推动从 Chain 向 Graph 迁移——LangChain v0.3 废弃了大量旧抽象，推荐用 LangGraph 做 Agent 类应用。但 LangChain 的生态组件（文档加载器、Embedding 封装）依然有价值。

**原生手写 Agent** 可获得更强的流程与性能控制，但需自行实现状态管理、重试、持久化和可观测性；LangGraph 更关注状态模式、节点边界、幂等与恢复。在安全 Agent 中，图结构可约束工具权限、审批路径和循环上限，并保留审计轨迹。

**和自研框架对比**：LangGraph 开箱能力和生态更完整；自研可针对业务做性能、协议和权限定制，但需自行维护状态持久化、重试、观测和版本兼容。

---

## LANGGRAPH-02 · LangGraph 条件边与异常分支如何设计和实现？

> **来源元数据** · 文件：`zero2Agent-绿皮书-Agent面试800问.pdf` · 章节：第2章 架构选型：ReAct、Plan-and-Execute 与 ToT 怎么选 · 页码：p78 · chunk_id：`LANGGRAPH-02`

**问题**：LangGraph 条件边与异常分支如何设计和实现？

**答案**：

LangGraph 通常把状态定义为节点之间传递的数据。条件边由**路由函数**读取状态并返回目标节点名，也可以通过映射把业务结果转换为不同分支。路由结果应有明确的默认或终止路径，避免状态异常导致无法继续。

**异常处理不要只依赖一个 flag**：

- 区分可重试错误、业务拒绝、超时和不可恢复错误。
- 记录结构化错误信息、重试次数与幂等键。
- 再转到重试、人工介入或失败收敛节点。

需要同时更新状态并改变下一跳时，可使用 **Command** 表达这两个动作。

**工程校验**：

- 图编译后检查节点和边的完整性。
- 用正常、异常、重试耗尽和重复执行用例验证。
- LangGraph 的图、条件路由和 Command 机制可参考其 Graph API 文档。

---

## LANGGRAPH-03 · LangGraph 的 State Snapshot 机制怎么实现？解决什么问题？

> **来源元数据** · 文件：`zero2Agent-绿皮书-Agent面试800问.pdf` · 章节：第8章 工程化踩坑：死循环、状态丢失与成本控制 · 页码：p344-345 · chunk_id：`LANGGRAPH-03`

**问题**：LangGraph 的 State Snapshot（状态快照）机制是怎么实现的？解决什么问题？

**答案**：

State Snapshot 本质是**基于 Checkpoint 的确定性状态管理**——让 Agent 的执行过程可追溯、可回退、可分叉。

**解决的核心问题**：Agent 执行多步任务时，中间任何一步可能失败或产生分支。没有快照机制，失败后只能从头重跑；有了快照，可以从任意中间状态恢复或分叉。

**实现机制**：

| 组件 | 职责 |
|---|---|
| State | 图执行的全局状态对象（TypedDict），包含所有节点共享的数据 |
| Checkpointer | 在每个节点执行后序列化并持久化当前 State |
| Thread | 一次完整的图执行实例，通过 `thread_id` 标识 |
| Checkpoint ID | 每个快照的唯一标识，支持精确回退到任意历史状态 |

**Checkpointer 的存储实现**：

| 存储后端 | 适用场景 |
|---|---|
| MemorySaver | 开发调试，内存存储，进程结束丢失 |
| SqliteSaver | 单机持久化，轻量部署 |
| PostgresSaver | 生产环境，多实例共享状态 |

**快照解决的三个工程问题**：

1. **Human-in-the-loop**：节点执行到需要人工确认时，保存快照暂停；人工审批后从快照恢复继续执行。
2. **错误恢复**：工具调用失败时回退到上一个快照，换策略重试，而不是从头重跑整个流程。
3. **状态分叉**：同一个快照可以沿不同路径继续执行（类似 Git 分支），用于 A/B 测试不同的 Agent 决策路径。

**和 Git 的类比**：

```text
Checkpoint ≈ Git Commit（记录某一刻的完整状态）
Thread     ≈ Git Branch（一条执行路径）
回退       ≈ Git Reset（回到历史状态）
分叉       ≈ Git Branch（从某个 Commit 开出新分支）
```

**持久化要求**：把 `thread_id`、`checkpoint_id`、父快照、状态版本和待执行位置原子写入可靠存储，并配置 TTL、加密、权限与幂等。HITL 节点发出 interrupt 后提交人工任务并暂停；审批结果写回任务，客户端携带 `thread_id` 和 `checkpoint_id` resume，恢复前校验版本，避免重复执行工具或消息。

---

## LANGGRAPH-04 · AgentState 的作用是什么？为什么不使用全局变量？

> **来源元数据** · 文件：`zero2Agent-绿皮书-Agent面试800问.pdf` · 章节：第8章 工程化踩坑：死循环、状态丢失与成本控制 · 页码：p356-357 · chunk_id：`LANGGRAPH-04`

**问题**：AgentState 的作用是什么？为什么不使用全局变量？

**答案**：

AgentState 解决的核心问题是状态的**可追踪、可回溯、可序列化**——这三点是全局变量做不到的。

**全局变量的致命问题**：

1. **不可追踪**：不知道谁在什么时候改了什么值，调试多步 Agent 像猜谜。
2. **不可回溯**：Agent 执行到第 5 步发现走错了，没法回到第 3 步的状态。
3. **不可序列化**：没法做 checkpoint 持久化，进程挂了状态全丢。
4. **并发不安全**：多个节点并行执行时，全局变量竞争写入导致数据覆盖。
5. **默认覆盖语义**：Python dict 赋值是覆盖，但 Agent 很多场景需要累加（如 messages 列表追加）。

**AgentState 的设计价值**：

| 能力 | 实现 |
|---|---|
| 状态版本化 | 每个节点执行后生成新版本的 State Snapshot |
| Checkpoint | 序列化到 SQLite/Redis，支持断点续跑 |
| Reducer 语义 | 字段可以定义 add（累加）而非 replace（覆盖） |
| 类型安全 | TypedDict 定义 Schema，节点间契约明确 |
| 调试追踪 | 每步状态变化有记录，出错时精确定位哪个节点改坏了什么 |

**LangGraph 的经典踩坑**：默认 State 是覆盖式更新。如果在 State 里放了 `messages: list`，节点 A 返回 `{"messages": [msg1]}`，节点 B 返回 `{"messages": [msg2]}`——结果是 B 覆盖 A，而不是追加。必须用 `Annotated[list, operator.add]` 声明累加语义。

---

## LANGGRAPH-05 · LangGraph 定义的搜索节点做不到并发执行吗？怎么做？

> **来源元数据** · 文件：`zero2Agent-绿皮书-Agent面试800问.pdf` · 章节：第8章 工程化踩坑：死循环、状态丢失与成本控制 · 页码：p322-324 · chunk_id：`LANGGRAPH-05`

**问题**：LangGraph 定义的搜索节点做不到并发执行吗？怎么做？

**答案**：

LangGraph 完全支持并发执行，有三种方式，适用场景不同。

**方式一：Fan-out / Fan-in（静态并行）**

在 graph 定义时，让多个节点从同一个上游节点出发，形成并行分支，最后汇聚到一个下游节点：

```python
graph.add_edge("plan_node", "search_node_1")
graph.add_edge("plan_node", "search_node_2")
graph.add_edge("plan_node", "search_node_3")
graph.add_edge("search_node_1", "merge_node")
graph.add_edge("search_node_2", "merge_node")
graph.add_edge("search_node_3", "merge_node")
```

三个 search 节点会并发执行，全部完成后进入 `merge_node`。适合编译时就知道要并行几路的场景。

**方式二：Send API（动态并行）**

并行数量在运行时才确定时，用 Send API 动态创建并行分支：

```python
from langgraph.types import Send

def plan_node(state):
    queries = state["search_queries"]
    # 运行时才知道有几个查询
    return [Send("search_node", {"query": q}) for q in queries]

graph.add_conditional_edges("plan_node", plan_node)
```

每个 Send 创建一个独立的并发执行分支，适合搜索数量取决于规划结果的场景。

**方式三：节点内部 asyncio 并发**

如果只是一个节点内部需要并发调用多个 API：

```python
import asyncio

async def search_node(state):
    queries = state["search_queries"]
    results = await asyncio.gather(*[
        search_api(q) for q in queries
    ])
    return {"search_results": results}
```

**状态合并是关键问题**：并发节点同时写同一个 State 字段会冲突。LangGraph 用 Reducer 函数解决：

```python
from typing import Annotated
import operator

class State(TypedDict):
    # operator.add 表示多个并发节点的结果做列表拼接
    search_results: Annotated[list, operator.add]
```

每个并发分支返回的 `search_results` 会被自动拼接成一个大列表，而不是互相覆盖。

**依赖分析**：互不读写同一状态、无顺序要求且副作用可隔离的调用可 fan-out；存在前置结果、共享写入或非幂等副作用时保持串行。并发还要设置限流、超时、失败隔离和有界协程，汇聚时按任务 ID 稳定合并，避免结果错配。

---

## LANGGRAPH-06 · 使用 LangGraph 开发 Agent，遇到最大的困难是什么？

> **来源元数据** · 文件：`zero2Agent-绿皮书-Agent面试800问.pdf` · 章节：第8章 工程化踩坑：死循环、状态丢失与成本控制 · 页码：p338-339 · chunk_id：`LANGGRAPH-06`

**问题**：使用 LangGraph 开发 Agent，遇到最大的困难是什么？

**答案**：

LangGraph 的核心价值是把 Agent 执行逻辑建模为有状态图，但这也带来几个实际开发中的痛点。

**困难一：状态设计是最大的架构决策**

所有节点共享一个 State 对象，State 字段设计直接决定整个 Agent 的行为。设计不好会导致：

- 字段太少 → 节点之间信息传递不够，每个节点都要重新推理。
- 字段太多 → 状态膨胀，调试困难，不相关字段可能干扰模型判断。
- 类型不对 → 并发节点写同一字段时覆盖（忘了用 Reducer）。

```python
# 常见错误
class BadState(TypedDict):
    messages: list          # 并发节点同时 append 会互相覆盖

# 正确
class GoodState(TypedDict):
    messages: Annotated[list, operator.add]  # Reducer 自动合并
```

**困难二：调试极其困难**

传统代码用断点就能调试。LangGraph 的执行是“图遍历 + 模型推理”的混合，出了问题很难定位：

- 不知道是模型推理错了、图的边条件判断错了，还是 State 传递有问题。
- 节点之间的数据流是隐式的（通过 State），不像函数调用那样有明确参数传递。
- 解法：用 LangSmith 做执行链追踪，每个节点的输入输出都可视化；对关键节点加日志断点。

**困难三：并发和状态合并**

LangGraph 支持 Fan-out 并行，但并发节点写回同一个 State 字段时必须用 Reducer 合并。初学时很容易忽略——结果是多个并发节点的输出互相覆盖，只剩最后一个。

**困难四：图的复杂度失控**

项目初期图很简单（3-5 个节点），但随着功能增加，边和条件判断快速膨胀。超过 10 个节点的图已经很难在脑子里追踪执行路径。

- 解法：用 subgraph 做模块化——把相关节点封装成子图，主图只编排子图之间的关系。
- 给每个条件边起有意义的名字，画出来能读懂。

**困难五：Checkpoint 和恢复**

Checkpoint 机制允许在任意节点暂停和恢复，但实际使用中序列化/反序列化经常出问题——特别是 State 包含不可序列化对象（数据库连接、模型实例）时。

| 困难 | 根因 | 解法 |
|---|---|---|
| 状态设计难 | State 全局共享，字段设计影响所有节点 | 先画数据流图再定义 State；并发字段必须加 Reducer |
| 调试难 | 图遍历 + 模型推理的混合 | 用 LangSmith 可视化执行链；关键节点加日志 |
| 并发合并 | Reducer 机制不直观 | 任何可能被并发写入的字段都显式定义 Reducer |
| 复杂度失控 | 节点和边增长后图不可读 | 用 subgraph 模块化；控制单图节点数 < 10 |
| Checkpoint 序列化 | State 包含不可序列化对象 | State 只放可序列化数据，非序列化对象放工厂函数 |

**LangGraph 的短板**：图和状态管理带来较高的开发维护成本，流程复杂后可读性、调试、持久化和跨版本迁移都较难；应通过节点级日志、状态快照和故障注入验证链路。

---

## LANGGRAPH-07 · 复杂 Agent 为什么拆成 LangGraph 子图而不是单条 Pipeline？

> **来源元数据** · 文件：`zero2Agent-绿皮书-Agent面试800问.pdf` · 章节：第7章 多智能体协作：角色分工、通信机制与冲突仲裁 · 页码：p296-297 · chunk_id：`LANGGRAPH-07`

**问题**：复杂 Agent 为什么拆成 LangGraph 子图而不是单条 Pipeline？子图的状态与 IO 契约如何设计？

**答案**：

单 Pipeline 适合步骤固定、失败语义简单的流程；当某个领域内部有**循环、条件路由、暂停恢复、独立重试或专属权限**时，拆成子图才能形成清晰故障域。

拆分边界应围绕**稳定业务能力和独立验收标准**，而不是“一节点一子图”。如果只是三步确定性转换，子图只会增加状态映射、checkpoint 和调试成本。

**状态与 IO 契约设计**：

- 父图只持有跨域最小状态，如 `task_id`、`goal`、`shared_facts`、`budget`、`status`。
- 子图维护自己的私有工作状态，不把草稿、工具原始返回和内部重试计数泄漏给父图。
- 边界通过**版本化 typed contract** 连接：
  - 输入包含目标、已验证证据、权限、deadline 与幂等键。
  - 输出使用判别联合区分 `success` / `need_input` / `retryable_error` / `terminal_error`，并携带结果、证据引用和可恢复 checkpoint。
- 共享字段要指定唯一 owner 和 reducer，避免两个子图同时覆盖同一状态。

**工程验证**：

- 验证契约兼容、超时/取消传播、重试幂等和 checkpoint 迁移。
- 对子图做独立单测与回放，再做父子图契约测试。
- Trace 同时保留父任务 ID、子图 run ID 和状态版本。

这样子图可以独立演进、降级和回滚，而父图无需理解其内部节点。

---

## ORCH-01 · Agent 的 Middleware（中间件）是什么？

> **来源元数据** · 文件：`zero2Agent-绿皮书-Agent面试800问.pdf` · 章节：第2章 架构选型：ReAct、Plan-and-Execute 与 ToT 怎么选 · 页码：p67 · chunk_id：`ORCH-01`

**问题**：讲一讲 Agent 的 Middleware（中间件）是什么？

**答案**：

Agent Middleware 和 Web 框架的中间件思想相同——在核心执行流的前后插入可组合的横切逻辑——但作用对象从 HTTP 请求变成了 Agent 的每一步决策。

**常见 Middleware 类型**：

| 阶段 | 中间件 | 职责 |
|---|---|---|
| 请求前 | Auth Middleware | 验证用户身份和权限 |
| 请求前 | Rate Limiter | Token 预算控制、QPS 限流 |
| 推理前 | Context Middleware | 注入记忆、检索结果、系统规则 |
| 推理前 | Safety Filter | 拦截 Prompt 注入、敏感输入 |
| 推理后 | Format Validator | 校验 JSON Schema、必填字段 |
| 推理后 | PII Redactor | 过滤模型输出中的个人信息 |
| 工具调用 | Tool Guard | 校验参数合法性、拦截危险操作 |
| 全局 | Trace / Log | 记录每步输入输出，支持回溯 |

**为什么用中间件模式而不是硬编码**：

1. **可组合**：不同场景按需组装不同中间件栈，不用改核心逻辑。
2. **可复用**：安全检查、日志记录等横切关注点写一次到处用。
3. **可测试**：每个中间件可以独立单测。
4. **关注点分离**：核心推理逻辑不被安全、日志、格式化等代码污染。

---

## ORCH-02 · 生产级 Agent 的执行循环包含哪些阶段？哪些必须显式状态化？

> **来源元数据** · 文件：`zero2Agent-绿皮书-Agent面试800问.pdf` · 章节：第2章 架构选型：ReAct、Plan-and-Execute 与 ToT 怎么选 · 页码：p41 · chunk_id：`ORCH-02`

**问题**：生产级 Agent 的执行循环包含哪些阶段？哪些必须显式状态化？

**答案**：

ReAct 的“思考 → 行动 → 观察”只是学术简化。生产级 Agent 的执行循环至少包含**七个阶段**：

```text
输入解析 → 上下文构建 → 规划/决策 → 参数校验 → 工具执行 → 结果校验 → 状态更新
```

**必须显式状态化（不能靠模型上下文承载）的内容**：

| 必须状态化的 | 原因 |
|---|---|
| 当前执行阶段 | 断点恢复、异常重入 |
| 已完成步骤和结果 | 防止重复执行 |
| 累计 token / 调用次数 | 成本控制和熔断 |
| 失败次数和失败原因 | 决定重试/降级/终止 |
| 用户确认的关键约束 | 防止被后续上下文淹没 |

**不需要状态化的**：模型的中间推理过程、工具返回的原始 JSON（提取关键字段后可丢弃）。

**核心认知**：学术论文里的 Agent 循环是三步（think-act-observe），生产级是七步。多出来的四步（输入解析、参数校验、结果校验、状态更新）全是工程防线。没有这四步，Agent 能跑 Demo 但上不了生产。

**模型通常返回三类 Action**：

1. 调用一个或多个工具并给出结构化参数。
2. 请求用户补充信息或确认高风险操作。
3. 直接生成最终答案或声明无法完成。

系统应校验 Action Schema、权限和状态，禁止把普通文本误当工具调用，并为并行调用、重试和终止设置明确边界。

---

## ORCH-03 · 使用 LangChain 构建 Agent 时有哪些核心模块？如何协作？

> **来源元数据** · 文件：`zero2Agent-绿皮书-Agent面试800问.pdf` · 章节：第16章 概念考察：Harness Engineering、Context Engineering 与前沿范式 · 页码：p685-686 · chunk_id：`ORCH-03`

**问题**：使用 LangChain 构建 Agent 时有哪些核心模块？各模块如何协作？

**答案**：

用 LangChain 构建 Agent，核心包括**模型、工具、Agent 执行循环、消息与状态**，以及可选的**中间件和结构化输出**。

**协作方式**：

- 模型根据提示和当前状态选择工具或结束。
- 工具执行外部检索、数据库或业务操作。
- 结果再回到循环，直到满足停止条件。

**工程约束**：

- 限制最大步数、超时和预算。
- 校验工具参数并隔离权限。
- 对写操作设置人工确认或幂等键。
- 记录轨迹以便排查。
- 不要把模型输出当作可信指令，应通过 Schema、沙箱和拒绝策略验证。
- 评估需覆盖任务成功率、工具调用准确性、延迟、成本及异常恢复，而非只看 Demo 对话效果。

**注意**：LangChain 提供模型、工具与 Agent 构建抽象，但框架提供抽象不等于业务已经可靠。工程上还要按需接入状态管理、中间件和观测，并验证异常恢复、权限和成本。

---

## ORCH-04 · LangChain 的传统 Chain 和 LCEL 有什么区别？LCEL 解决了哪些工程问题？

> **来源元数据** · 文件：`zero2Agent-绿皮书-Agent面试800问.pdf` · 章节：第16章 概念考察：Harness Engineering、Context Engineering 与前沿范式 · 页码：p689-690 · chunk_id：`ORCH-04`

**问题**：LangChain 的传统 Chain 和 LCEL 有什么区别？LCEL 解决了哪些工程问题？

**答案**：

传统 Chain 往往由具体类封装固定调用流程，扩展、并行和流式行为取决于各类实现。

LCEL 把 Prompt、模型、解析器、Retriever 和自定义函数统一抽象为 **Runnable**，通过 `|`、并行映射和分支组合声明数据流，并统一提供 `invoke` / `batch` / `stream` / `async`、配置传递、重试与 tracing 接口。

它的价值不只是语法短，而是让组合后的链仍保留**批处理、流式、异步和观测能力**，便于局部替换和测试。

**边界**：LCEL 适合无复杂持久状态的可组合数据流；需要循环、长期状态、人工中断和 checkpoint 时，应使用 LangGraph 等状态图，不要把 LCEL 管道硬拗成工作流引擎。

---

## ORCH-05 · Harness Engineering 是什么？如何构建一个 Harness 体系？

> **来源元数据** · 文件：`zero2Agent-绿皮书-Agent面试800问.pdf` · 章节：第16章 概念考察：Harness Engineering、Context Engineering 与前沿范式 · 页码：p673-674 · chunk_id：`ORCH-05`

**问题**：Harness Engineering 是什么？如果让你构建一个 Harness 体系，你会做哪些工作？

**答案**：

Harness 的原意是“线束”——把散乱的线缆约束成有序的束。在 Agent 工程中，**Harness Engineering 是用工程化手段约束和增强 Agent 行为的系统方法论**。核心思想：模型是引擎，Harness 是方向盘、安全带和仪表盘。

**Harness 的三层结构**：

| 层次 | 职责 | 典型实现 |
|---|---|---|
| 约束层 | 告诉 Agent 什么能做、什么不能做 | Rules（CLAUDE.md）、安全护栏、权限白名单 |
| 增强层 | 给 Agent 提供可复用的能力和知识 | Skills、动态工具注册、上下文模板 |
| 验证层 | 评估 Agent 行为是否符合预期 | 可重复评测环境、自动打分、日志采集、回归测试 |

**验证层是最容易被忽视但最关键的**——没有可重复的评测环境，你不知道 Prompt 改动是变好了还是变差了。

**项目中的三类用法**：

1. 回归固定用例，确保改动不破坏已有能力。
2. 对比 Prompt / 模型版本，量化改进效果。
3. 日志归因，失败时精准定位是约束不够、工具出错，还是模型幻觉。

**可补充的方向**：

- 更接近真实业务的“半合成”评测环境（不是纯 mock，而是真实 API + 可控输入）。
- 对抗性用例，测试安全边界。
- 成本与性能的持续监控。

**核心价值**：不是规定 Agent 怎么做，而是确保它在安全范围内自主做事。

---

## 本文件覆盖的原始章节

- 第2章《架构选型：ReAct、Plan-and-Execute 与 ToT 怎么选》p33-82
- 第7章《多智能体协作：角色分工、通信机制与冲突仲裁》p269-304
- 第8章《工程化踩坑：死循环、状态丢失与成本控制》p305-378
- 第16章《概念考察：Harness Engineering、Context Engineering 与前沿范式》p673-692