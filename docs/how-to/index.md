# How-to guides

Task-oriented recipes. Each guide answers a specific question: how do I do *this*?

If you're new to AIMU, start with the [tutorials](../tutorials/index.md) instead; those build a working mental model. How-to guides assume you already know the basics and want the steps for a particular task.

## Working with models

- [Compare models](compare-models.md): find out what a model can do: capability flags, the same task across providers, token cost, what a run did, then `Benchmark` at scale
- [Observe a run](observe-a-run.md): attach `events=` to see turn-by-turn telemetry, `last_request` for the exact payload sent, and a worked OpenTelemetry-shaped sink
- [Switch providers](switch-providers.md): change backends without changing call sites
- [Download models](download-models.md): see what is installed, `aimu.pull()` ahead of time, `pull=True`, and `ModelNotInstalledError`
- [Add a new model](add-new-model.md): register a model enum member
- [Add or update a provider](add-new-provider.md): write a provider client and wire it into the factory
- [Stream output](stream-output.md): `stream=True`, phase filtering, helpers
- [Get structured output](use-structured-output.md): `schema=` on `chat()` / `generate()` returns a typed dataclass/Pydantic object; native enforcement with a parse fallback
- [Control thinking effort](control-thinking.md): `thinking=` to turn reasoning off or set an effort level, portably across providers
- [Set the context length](set-context-length.md): `context_length` in `generate_kwargs`, as a client default or per request
- [Manage context](manage-context.md): mask, trim, or summarize a conversation by hand, or compact every request via `Agent(compaction=...)` with `aimu.context.compaction`'s ready-made compactions
- [Use async (`aio`)](use-async.md): embed AIMU in async apps; `asyncio.TaskGroup`-backed `Parallel`
- [Handle vision input](handle-vision.md): pass images via `images=`
- [Generate images](generate-images.md): `aimu.image_client()` / `generate_image()` with HuggingFace `diffusers` + Google Nano Banana
- [Generate audio](generate-audio.md): `aimu.audio_client()` / `generate_audio()` with HuggingFace MusicGen, AudioLDM2, and Stable Audio
- [Generate speech](generate-speech.md): `aimu.speech_client()` / `generate_speech()` for TTS with HuggingFace MMS-TTS/BARK or OpenAI tts-1/tts-1-hd
- [Embed text](use-embeddings.md): `aimu.embedding_client()` / `embed()` with OpenAI, Ollama, or local HuggingFace sentence-transformers; plug into `SemanticMemoryStore`
- [Iterative image refinement](iterative-image-refinement.md): a generate → evaluate → refine loop, built two ways (agent-directed vs code-directed)
- [Iterative text refinement](iterative-text-refinement.md): the GPU-free text twin of the above; generate → judge → refine across a code loop, an agent, a workflow class, and two search strategies

## Tools

- [Add a custom tool](add-custom-tool.md): `@tool` decorator rules and patterns
- [Use MCP tools](use-mcp-tools.md): cross-process tools via FastMCP
- [Gate tool calls](gate-tool-calls.md): an approval hook to confirm or block risky tool calls
- [Fetch HTML and submit web forms](browse-and-submit-forms.md): raw HTML, form discovery, GET/POST with a shared session
- [Read long web pages](read-web-pages.md): fetch a page once and let only the passages that answer the question into context
- [Cancel a run](cancel-a-run.md): stop an in-flight async run with `RunHandle` and resume from partial state

## Agents and workflows

- [Use skills](use-skills.md): `SkillAgent` and the `SKILL.md` format
- [Build a personal assistant](build-personal-assistant.md): channels, a scheduler, and runtime skill authoring for an always-on assistant
- [Build an orchestrator](build-orchestrator.md): `OrchestratorAgent.assemble` or subclass
- [Spawn sub-agents](spawn-subagents.md): `make_subagent_tool` for dynamic, parallel, isolated sub-agents (the runtime complement to `OrchestratorAgent`), and `observer=` for watching a spawn's progress
- [Give a running agent an inbox](use-an-inbox.md): `Inbox` delivers a user message to a run already in progress, at the next round boundary
- [Connect agents (A2A)](connect-agents-a2a.md): consume a remote agent as a `Runner`, or expose one with `serve_a2a`
- [Plan, execute, evaluate, replan](plan-execute-evaluate.md): `PlanExecuteEvaluator` for tasks with measurable success criteria

## Memory and persistence

- [Persist conversations](persist-conversations.md): `ConversationManager`
- [Use sessions (multi-user)](use-sessions.md): per-conversation state keyed by `channel:sender` via `SessionStore`
- [Use semantic memory](use-semantic-memory.md): `SemanticMemoryStore`
- [Use document memory](use-document-memory.md): `DocumentStore`
- [Use topic memory](use-topic-memory.md): `make_topic_memory_tools`, an agent's memory in Markdown files you can edit
- [Retrieval-augmented generation](use-rag.md): use `aimu.rag` to chunk, retrieve, rerank, and ground answers in your documents

## Prompts and evaluation

- [Tune prompts](tune-prompts.md): hill-climbing optimisation against labelled data
- [Benchmark models](benchmark-models.md): multi-model comparison harness
- [Integrate DeepEval](integrate-deepeval.md): use DeepEval metrics as scorers / judges
