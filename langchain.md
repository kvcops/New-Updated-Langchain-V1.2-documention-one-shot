# LangChain v1 Documentation

## 1. Introduction & Scope

### Overview

LangChain is a Python framework for building AI applications powered by Large Language Models (LLMs). It provides standardized interfaces for:

- **Chat models** across major providers (OpenAI, Anthropic, Google, Azure, AWS Bedrock, HuggingFace)
- **Agents** that combine LLMs with tools to reason and act iteratively
- **Tools** for extending agent capabilities with external functions
- **Middleware** for customizing agent behavior
- **Memory systems** for maintaining conversation state
- **Structured output** for predictable response formats

### Requirements

- Python 3.10+
- LangChain core package
- Provider-specific integration packages

### Installation

**Core Package:**

```bash
# Using pip
pip install -U langchain

# Using uv
uv add langchain
```

**Provider Integrations:**

```bash
# OpenAI
pip install -U langchain-openai

# Anthropic
pip install -U langchain-anthropic

# Google GenAI
pip install -U "langchain[google-genai]"

# AWS Bedrock
pip install -U "langchain[aws]"

# Azure OpenAI
pip install -U "langchain[openai]"

# HuggingFace
pip install -U "langchain[huggingface]"
```

### Architecture Summary

LangChain v1 is built around these core abstractions:

| Component | Description |
|-----------|-------------|
| `create_agent` | Factory function for production-ready agents |
| `init_chat_model` | Unified interface for initializing chat models |
| `@tool` decorator | Creates tools from Python functions |
| `AgentMiddleware` | Intercepts and modifies agent execution |
| `AgentState` | TypedDict-based state management |
| Checkpointers | Persistence for short-term memory |

### Key Changes in v1

- **State schemas must be `TypedDict`** — Pydantic models and dataclasses are no longer supported for agent state
- **Structured output requires explicit strategy** — Pass `ToolStrategy` or `ProviderStrategy`, not raw schemas
- **Middleware is the preferred extension point** — Custom state should be defined via middleware
- **Content blocks standardization** — New `content_blocks` property for provider-agnostic content access

### Scope of This Document

This documentation covers:

- Core agent and model APIs
- Tool creation and integration
- Middleware and lifecycle hooks
- Short-term memory (checkpointers) and long-term memory (stores)
- Structured output strategies
- Context engineering patterns
- Multi-agent architectures
- Model Context Protocol (MCP) integration

---

## 2. Core Concepts

### Agents

Agents combine language models with tools to create systems that reason about tasks, decide which tools to use, and iteratively work towards solutions.

#### Creating Agents

Use `create_agent` to build production-ready agents:

```python
from langchain.agents import create_agent

agent = create_agent(
    model="claude-sonnet-4-5-20250929",
    tools=[get_weather],
    system_prompt="You are a helpful assistant",
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in SF?"}]}
)
```

#### Agent Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `model` | `str` or `BaseChatModel` | Model identifier or instance |
| `tools` | `list` | List of tools available to the agent |
| `system_prompt` | `str` or `SystemMessage` | Instructions for agent behavior |
| `response_format` | `ToolStrategy` / `ProviderStrategy` | Structured output configuration |
| `middleware` | `list[AgentMiddleware]` | Execution interceptors |
| `checkpointer` | `BaseCheckpointSaver` | Persistence for memory |
| `state_schema` | `type[TypedDict]` | Custom state schema (must extend `AgentState`) |
| `context_schema` | `type` | Runtime context type definition |

#### The ReAct Loop

Agents follow the ReAct pattern (Reasoning + Acting):

1. **Receive input** → Model processes user message
2. **Reason** → Model decides if tools are needed
3. **Act** → Execute tool calls
4. **Observe** → Feed tool results back to model
5. **Repeat** → Continue until model produces final answer

```
Human Message → AI Message (tool calls) → Tool Message → AI Message (final answer)
```

#### Agent Invocation

```python
# Single invocation
result = agent.invoke({"messages": [{"role": "user", "content": "Hello"}]})

# With thread persistence
config = {"configurable": {"thread_id": "conversation-1"}}
result = agent.invoke({"messages": message}, config=config)

# Streaming
for chunk in agent.stream({"messages": message}, stream_mode="values"):
    print(chunk["messages"][-1])
```

---

### Tools

Tools give agents the ability to perform actions beyond text generation.

#### Defining Tools

```python
from langchain.tools import tool

@tool
def get_weather(location: str) -> str:
    """Get weather for a given city."""
    return f"It's sunny in {location}!"
```

**Best practices for tool definitions:**

- Use descriptive function names
- Write clear docstrings (used as tool descriptions)
- Type-hint all parameters
- Return strings or structured data

#### Tool with Runtime Access

```python
from langchain.tools import tool, ToolRuntime

@tool
def get_user_info(runtime: ToolRuntime) -> str:
    """Get current user information."""
    user_id = runtime.context.user_id
    state = runtime.state
    store = runtime.store
    return f"User: {user_id}"
```

`ToolRuntime` provides access to:

- `runtime.context` — Immutable runtime context
- `runtime.state` — Current agent state
- `runtime.store` — Long-term memory store
- `runtime.tool_call_id` — ID of current tool call

#### Tool Error Handling

Use middleware to handle tool errors:

```python
from langchain.agents.middleware import wrap_tool_call
from langchain.messages import ToolMessage

@wrap_tool_call
def handle_tool_errors(request, handler):
    try:
        return handler(request)
    except Exception as e:
        return ToolMessage(
            content=f"Tool error: {str(e)}",
            tool_call_id=request.tool_call["id"]
        )
```

---

### Messages

Messages are the fundamental unit of context for models.

#### Message Types

| Type | Role | Purpose |
|------|------|---------|
| `SystemMessage` | `system` | Model instructions and behavior |
| `HumanMessage` | `user` | User input |
| `AIMessage` | `assistant` | Model responses |
| `ToolMessage` | `tool` | Tool execution results |

#### Creating Messages

```python
from langchain.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage

messages = [
    SystemMessage("You are a helpful assistant."),
    HumanMessage("Hello!"),
    AIMessage("Hi there! How can I help?"),
]
```

**Dictionary format (OpenAI-compatible):**

```python
messages = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Hello!"},
    {"role": "assistant", "content": "Hi there!"},
]
```

#### AIMessage Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `text` | `str` | Text content |
| `content` | `str \| list` | Raw content (may include blocks) |
| `content_blocks` | `list[dict]` | Standardized content blocks |
| `tool_calls` | `list[dict]` | Tool calls made by model |
| `usage_metadata` | `dict` | Token counts |
| `response_metadata` | `dict` | Provider-specific metadata |

#### Content Blocks

Access standardized content via `content_blocks`:

```python
response = model.invoke("Explain this")
for block in response.content_blocks:
    if block["type"] == "text":
        print(block["text"])
    elif block["type"] == "reasoning":
        print(f"Reasoning: {block['reasoning']}")
```

**Standard block types:**

- `text` — Standard text output
- `reasoning` — Model reasoning steps
- `image` — Image data (URL, base64, or file_id)
- `audio` — Audio data
- `video` — Video data
- `file` — Generic files (PDF, etc.)
- `tool_call` — Function calls
- `server_tool_call` — Server-side tool invocations
- `server_tool_result` — Server-side tool results

---

### Middleware

Middleware intercepts and modifies agent execution at specific points.

#### Hook Types

**Node-style hooks** (run sequentially):

- `before_agent` — Before agent starts
- `before_model` — Before each model call
- `after_model` — After each model response
- `after_agent` — After agent completes

**Wrap-style hooks** (wrap execution):

- `wrap_model_call` — Around each model call
- `wrap_tool_call` — Around each tool call

#### Decorator-Based Middleware

```python
from langchain.agents.middleware import before_model, wrap_model_call

@before_model
def log_messages(state, runtime):
    print(f"Messages: {len(state['messages'])}")
    return None  # No state changes

@wrap_model_call
def retry_on_error(request, handler):
    for attempt in range(3):
        try:
            return handler(request)
        except Exception as e:
            if attempt == 2:
                raise
```

#### Class-Based Middleware

```python
from langchain.agents.middleware import AgentMiddleware

class LoggingMiddleware(AgentMiddleware):
    def before_model(self, state, runtime):
        print(f"Calling model with {len(state['messages'])} messages")
        return None

    def after_model(self, state, runtime):
        print(f"Model responded")
        return None
```

#### Execution Order

```python
agent = create_agent(model, middleware=[mw1, mw2, mw3])
```

- `before_*` hooks: mw1 → mw2 → mw3
- `after_*` hooks: mw3 → mw2 → mw1 (reverse)
- `wrap_*` hooks: mw1 wraps mw2 wraps mw3 (nested)

#### Agent Jumps

Exit early from middleware using `jump_to`:

```python
from langchain.agents.middleware import after_model, hook_config

@after_model
@hook_config(can_jump_to=["end"])
def check_blocked(state, runtime):
    if "BLOCKED" in state["messages"][-1].content:
        return {"jump_to": "end"}
    return None
```

**Jump targets:** `"end"`, `"tools"`, `"model"`

---

## 3. Models & Integrations

### Initializing Models

Use `init_chat_model` for a unified interface across providers:

```python
from langchain.chat_models import init_chat_model

# OpenAI
model = init_chat_model("gpt-4.1")

# Anthropic
model = init_chat_model("claude-sonnet-4-5-20250929")

# Google
model = init_chat_model("gemini-2.0-flash")

# With explicit provider
model = init_chat_model("gpt-4o", model_provider="openai")
```

#### Model String Formats

```python
# Short form (requires installed provider package)
model = init_chat_model("gpt-4o")

# Provider prefix
model = init_chat_model("openai:gpt-4o")
model = init_chat_model("anthropic:claude-3-5-sonnet-latest")

# Full path (for custom endpoints)
model = init_chat_model("openai:gpt-4o", base_url="https://custom-api.com/v1")
```

---

### Key Methods

#### `invoke()`

Single synchronous call:

```python
response = model.invoke("What is 2+2?")
print(response.text)  # "4"

# With messages
response = model.invoke([
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Hello!"}
])
```

#### `stream()`

Token-by-token streaming:

```python
for chunk in model.stream("Tell me a story"):
    print(chunk.text, end="", flush=True)
```

#### `batch()`

Process multiple inputs concurrently:

```python
responses = model.batch([
    "What is the capital of France?",
    "What is the capital of Germany?",
    "What is the capital of Italy?"
])
```

#### Async Variants

```python
# Async invoke
response = await model.ainvoke("Hello")

# Async stream
async for chunk in model.astream("Tell me a story"):
    print(chunk.text)

# Async batch
responses = await model.abatch(["Q1", "Q2", "Q3"])
```

---

### Model Parameters

```python
model = init_chat_model(
    "gpt-4o",
    temperature=0.7,          # Creativity (0.0-2.0)
    max_tokens=1000,          # Max output tokens
    top_p=0.9,                # Nucleus sampling
    stop=["END"],             # Stop sequences
    seed=42,                  # Reproducibility
)
```

#### Runtime Parameter Override

```python
# Override at call time
response = model.invoke(
    "Generate ideas",
    temperature=1.0,
    max_tokens=500
)
```

---

### Tool Calling

Bind tools to a model for function calling:

```python
from langchain.tools import tool

@tool
def get_weather(city: str) -> str:
    """Get weather for a city."""
    return f"Sunny in {city}"

# Bind tools
model_with_tools = model.bind_tools([get_weather])

# Invoke
response = model_with_tools.invoke("What's the weather in Paris?")

# Access tool calls
for call in response.tool_calls:
    print(f"Tool: {call['name']}, Args: {call['args']}")
```

#### Parallel Tool Calls

Models may call multiple tools in a single response:

```python
response = model_with_tools.invoke("Weather in Paris and London?")
# response.tool_calls may contain 2 tool calls
```

#### Force Tool Usage

```python
# Require specific tool
model_with_tools = model.bind_tools(
    [get_weather],
    tool_choice={"type": "function", "function": {"name": "get_weather"}}
)

# Require any tool
model_with_tools = model.bind_tools([get_weather], tool_choice="required")

# Disable tools for this call
model_with_tools = model.bind_tools([get_weather], tool_choice="none")
```

---

### Structured Output

Force models to return data matching a schema.

#### Using `with_structured_output()`

```python
from pydantic import BaseModel, Field

class MovieReview(BaseModel):
    """A movie review."""
    title: str = Field(description="Movie title")
    rating: int = Field(ge=1, le=5, description="Rating 1-5")
    summary: str = Field(description="Brief summary")

structured_model = model.with_structured_output(MovieReview)
result = structured_model.invoke("Review the movie Inception")
# result is a MovieReview instance
```

#### Schema Types Supported

- **Pydantic models** — Full validation
- **TypedDict** — Lightweight typing
- **Dataclasses** — Python stdlib
- **JSON Schema** — Raw dict specification

```python
# TypedDict
from typing_extensions import TypedDict

class Review(TypedDict):
    title: str
    rating: int

# JSON Schema
schema = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "rating": {"type": "integer", "minimum": 1, "maximum": 5}
    },
    "required": ["title", "rating"]
}
```

---

### Multimodal Support

#### Image Input

```python
# URL
response = model.invoke([
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe this image"},
            {"type": "image", "url": "https://example.com/image.jpg"}
        ]
    }
])

# Base64
response = model.invoke([
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "What's in this image?"},
            {"type": "image", "base64": "<base64-data>", "mime_type": "image/jpeg"}
        ]
    }
])
```

#### Audio Input

```python
response = model.invoke([
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Transcribe this audio"},
            {"type": "audio", "url": "https://example.com/audio.mp3"}
        ]
    }
])
```

#### File Input

```python
response = model.invoke([
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Summarize this document"},
            {"type": "file", "url": "https://example.com/doc.pdf"}
        ]
    }
])
```

---

### Reasoning Models

Some models expose reasoning traces:

```python
model = init_chat_model("o1")
response = model.invoke("Solve this complex problem...")

for block in response.content_blocks:
    if block["type"] == "reasoning":
        print(f"Reasoning: {block['reasoning']}")
    elif block["type"] == "text":
        print(f"Answer: {block['text']}")
```

#### Enable Extended Thinking (Anthropic)

```python
model = init_chat_model(
    "claude-sonnet-4-5-20250929",
    thinking={"type": "enabled", "budget_tokens": 5000}
)
```

---

### Local Models

#### Ollama

```python
model = init_chat_model("ollama:llama3.2")
```

#### LlamaCpp

```python
from langchain_community.chat_models import ChatLlamaCpp

model = ChatLlamaCpp(
    model_path="/path/to/model.gguf",
    n_ctx=4096,
    n_gpu_layers=-1  # Use all GPU layers
)
```

---

### Provider Configuration

#### Base URL / Proxy

```python
model = init_chat_model(
    "gpt-4o",
    base_url="https://my-proxy.com/v1",
    api_key="my-key"
)
```

#### Rate Limiting

```python
from langchain_core.rate_limiters import InMemoryRateLimiter

limiter = InMemoryRateLimiter(
    requests_per_second=1,
    max_bucket_size=10
)

model = init_chat_model("gpt-4o", rate_limiter=limiter)
```

#### Token Usage Tracking

```python
response = model.invoke("Hello")
print(response.usage_metadata)
# {'input_tokens': 5, 'output_tokens': 10, 'total_tokens': 15}
```

---

### Supported Providers

| Provider | Package | Model Examples |
|----------|---------|----------------|
| OpenAI | `langchain-openai` | `gpt-4o`, `gpt-4.1`, `o1` |
| Anthropic | `langchain-anthropic` | `claude-sonnet-4-5-20250929`, `claude-3-5-haiku-latest` |
| Google | `langchain[google-genai]` | `gemini-2.0-flash`, `gemini-1.5-pro` |
| AWS Bedrock | `langchain[aws]` | `anthropic.claude-3-sonnet`, `amazon.titan-text` |
| Azure OpenAI | `langchain[openai]` | Configured via deployment name |
| Ollama | `langchain-ollama` | `llama3.2`, `mistral`, `codellama` |
| HuggingFace | `langchain[huggingface]` | Hub model IDs |

---

## 4. Memory

Memory enables agents to retain information across interactions. LangChain provides two types:

- **Short-term memory** — Persists conversation history within a session (thread)
- **Long-term memory** — Stores information across sessions and users

---

### Short-Term Memory (Checkpointers)

Short-term memory preserves conversation state within a thread using checkpointers.

#### Basic Setup

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    "gpt-4o",
    tools=[get_user_info],
    checkpointer=InMemorySaver()  # Enable memory
)

# Each thread maintains its own conversation history
config = {"configurable": {"thread_id": "user-123-session-1"}}

agent.invoke({"messages": "Hi, my name is Bob"}, config)
agent.invoke({"messages": "What's my name?"}, config)  # Remembers "Bob"
```

#### Production Checkpointers

For production, use database-backed checkpointers:

```python
# PostgreSQL
from langgraph.checkpoint.postgres import PostgresSaver

DB_URI = "postgresql://user:pass@localhost:5432/db"
with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    checkpointer.setup()  # Create tables
    agent = create_agent("gpt-4o", tools=tools, checkpointer=checkpointer)
```

**Available checkpointers:**

| Checkpointer | Package | Use Case |
|--------------|---------|----------|
| `InMemorySaver` | `langgraph` | Development/testing |
| `PostgresSaver` | `langgraph-checkpoint-postgres` | Production |
| `SqliteSaver` | `langgraph-checkpoint-sqlite` | Local persistence |

#### Thread Management

```python
# Thread-specific configuration
config = {"configurable": {"thread_id": "conversation-abc"}}

# Different threads are isolated
config_a = {"configurable": {"thread_id": "user-1"}}
config_b = {"configurable": {"thread_id": "user-2"}}

agent.invoke({"messages": "I'm Alice"}, config_a)
agent.invoke({"messages": "I'm Bob"}, config_b)
# Each thread maintains separate history
```

---

### Long-Term Memory (Stores)

Stores persist information across sessions and threads.

#### Basic Store Usage

```python
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()

agent = create_agent(
    "gpt-4o",
    tools=[save_preference, get_preference],
    store=store
)
```

#### Store Operations

```python
# In a tool
@tool
def save_user_preference(key: str, value: str, runtime: ToolRuntime) -> str:
    """Save a user preference."""
    user_id = runtime.context.user_id
    store = runtime.store
    
    # Get existing preferences
    existing = store.get(("preferences",), user_id)
    prefs = existing.value if existing else {}
    
    # Update and save
    prefs[key] = value
    store.put(("preferences",), user_id, prefs)
    
    return f"Saved {key}={value}"

@tool
def get_user_preferences(runtime: ToolRuntime) -> str:
    """Get all user preferences."""
    user_id = runtime.context.user_id
    store = runtime.store
    
    result = store.get(("preferences",), user_id)
    return str(result.value) if result else "No preferences found"
```

#### Store API

| Method | Description |
|--------|-------------|
| `store.get(namespace, key)` | Retrieve item by namespace and key |
| `store.put(namespace, key, value)` | Store/update item |
| `store.delete(namespace, key)` | Remove item |
| `store.search(namespace, filter)` | Search items |

---

### Custom Agent State

Extend `AgentState` to add custom fields:

```python
from langchain.agents import create_agent, AgentState
from typing_extensions import NotRequired

class CustomState(AgentState):
    user_id: str
    preferences: NotRequired[dict]
    session_count: NotRequired[int]

agent = create_agent(
    "gpt-4o",
    tools=[get_user_info],
    state_schema=CustomState,
    checkpointer=InMemorySaver()
)

# Pass custom state on invocation
result = agent.invoke({
    "messages": [{"role": "user", "content": "Hello"}],
    "user_id": "user-123",
    "preferences": {"theme": "dark"}
}, config)
```

---

### Message Management Patterns

Long conversations can exceed context windows. Use these patterns to manage message history.

#### Trim Messages

Keep only recent messages:

```python
from langchain.agents.middleware import before_model
from langchain.messages import RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

@before_model
def trim_messages(state, runtime):
    """Keep only the last few messages."""
    messages = state["messages"]
    
    if len(messages) <= 5:
        return None  # No changes
    
    # Keep first (system) and last 4 messages
    first_msg = messages[0]
    recent = messages[-4:]
    
    return {
        "messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            first_msg,
            *recent
        ]
    }
```

#### Delete Messages

Remove specific messages:

```python
from langchain.messages import RemoveMessage

@after_model
def delete_old_messages(state, runtime):
    """Remove oldest messages when limit exceeded."""
    messages = state["messages"]
    if len(messages) > 20:
        # Remove first 5 messages
        return {"messages": [RemoveMessage(id=m.id) for m in messages[:5]]}
    return None
```

#### Summarize Messages

Use `SummarizationMiddleware` for automatic summarization:

```python
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model="gpt-4o",
    tools=[],
    middleware=[
        SummarizationMiddleware(
            model="gpt-4o-mini",        # Model for summarization
            trigger=("tokens", 4000),    # Trigger at 4000 tokens
            keep=("messages", 20)        # Keep last 20 messages
        )
    ],
    checkpointer=InMemorySaver()
)
```

**SummarizationMiddleware Parameters:**

| Parameter | Description |
|-----------|-------------|
| `model` | Model for summarization (can be cheaper/faster) |
| `trigger` | When to trigger: `("tokens", N)` or `("messages", N)` |
| `keep` | What to preserve: `("messages", N)` or `("tokens", N)` |

---

### Accessing Memory in Tools

#### Read State

```python
@tool
def check_conversation_length(runtime: ToolRuntime) -> str:
    """Check conversation history length."""
    messages = runtime.state.get("messages", [])
    return f"Conversation has {len(messages)} messages"
```

#### Write State via Command

```python
from langgraph.types import Command
from langchain.messages import ToolMessage

@tool
def set_user_verified(runtime: ToolRuntime) -> Command:
    """Mark user as verified in state."""
    return Command(
        update={
            "messages": [
                ToolMessage(
                    content="User verified",
                    tool_call_id=runtime.tool_call_id
                )
            ],
            "is_verified": True
        }
    )
```

---

### Memory Best Practices

1. **Use thread IDs consistently** — Map to user sessions or conversation IDs
2. **Choose appropriate checkpointer** — `InMemorySaver` for dev, database for production
3. **Implement message management** — Prevent context window overflow
4. **Separate short-term and long-term** — Use checkpointers for conversation, stores for persistent data
5. **Handle missing state gracefully** — Use `.get()` with defaults

---

## 5. Structured Output

Structured output ensures agents return data in predictable formats. LangChain provides two strategies for agents.

---

### Response Format Parameter

Use `response_format` in `create_agent` to enable structured output:

```python
from langchain.agents import create_agent
from pydantic import BaseModel, Field

class OrderSummary(BaseModel):
    """Summary of a customer order."""
    order_id: str = Field(description="Order identifier")
    total: float = Field(description="Total amount")
    items: list[str] = Field(description="List of items")

agent = create_agent(
    model="gpt-4o",
    tools=[get_order_details],
    response_format=OrderSummary  # Auto-selects best strategy
)

result = agent.invoke({"messages": "Summarize order #12345"})
print(result["structured_response"])  # OrderSummary instance
```

The structured response is available in `result["structured_response"]`.

---

### ProviderStrategy (Native)

Uses provider-native structured output APIs. Most reliable when available.

```python
from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy
from pydantic import BaseModel, Field

class ContactInfo(BaseModel):
    name: str = Field(description="Person's name")
    email: str = Field(description="Email address")
    phone: str = Field(description="Phone number")

agent = create_agent(
    model="gpt-4o",
    response_format=ProviderStrategy(ContactInfo)
)
```

#### ProviderStrategy Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `schema` | `type` | Pydantic model, TypedDict, dataclass, or JSON schema |
| `strict` | `bool` | Enable strict schema adherence (requires `langchain>=1.2`) |

**When to use:** OpenAI, Anthropic, Google Gemini, or other providers with native structured output support.

---

### ToolStrategy (Tool Calling)

Uses tool calling to achieve structured output. Works with any model supporting tools.

```python
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from pydantic import BaseModel, Field
from typing import Literal

class ProductReview(BaseModel):
    """Product review analysis."""
    rating: int = Field(ge=1, le=5, description="Rating 1-5")
    sentiment: Literal["positive", "negative", "neutral"]
    key_points: list[str] = Field(description="Key review points")

agent = create_agent(
    model="gpt-4o",
    tools=[search_products],
    response_format=ToolStrategy(ProductReview)
)
```

#### ToolStrategy Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `schema` | `type` | Schema type (supports Union types) |
| `tool_message_content` | `str` | Custom message for tool response |
| `handle_errors` | `bool \| str \| Callable` | Error handling strategy |

---

### Schema Types

All strategies support multiple schema definitions:

#### Pydantic Model

```python
from pydantic import BaseModel, Field

class Ticket(BaseModel):
    """Support ticket."""
    category: str = Field(description="Issue category")
    priority: str = Field(description="low, medium, or high")
    summary: str = Field(description="Brief description")
```

#### TypedDict

```python
from typing_extensions import TypedDict

class Ticket(TypedDict):
    category: str
    priority: str
    summary: str
```

#### Dataclass

```python
from dataclasses import dataclass

@dataclass
class Ticket:
    category: str
    priority: str
    summary: str
```

#### JSON Schema

```python
schema = {
    "type": "object",
    "properties": {
        "category": {"type": "string"},
        "priority": {"type": "string", "enum": ["low", "medium", "high"]},
        "summary": {"type": "string"}
    },
    "required": ["category", "priority", "summary"]
}

agent = create_agent(
    model="gpt-4o",
    response_format=ToolStrategy(schema)
)
```

#### Union Types (Multiple Schemas)

```python
from typing import Union

class ProductReview(BaseModel):
    rating: int
    summary: str

class CustomerComplaint(BaseModel):
    issue_type: str
    severity: str
    description: str

agent = create_agent(
    model="gpt-4o",
    response_format=ToolStrategy(Union[ProductReview, CustomerComplaint])
)
# Model chooses appropriate schema based on context
```

---

### Error Handling

ToolStrategy provides automatic retry on validation errors.

#### Default Error Handling

```python
# Enabled by default (handle_errors=True)
agent = create_agent(
    model="gpt-4o",
    response_format=ToolStrategy(ProductReview)  # Auto-retries on errors
)
```

When validation fails, the agent receives an error message and retries:

```
================================= Tool Message =================================
Error: Failed to parse structured output: rating must be between 1 and 5
Please fix your mistakes.
```

#### Custom Error Message

```python
ToolStrategy(
    schema=ProductReview,
    handle_errors="Please provide a valid rating (1-5) and summary."
)
```

#### Handle Specific Exceptions

```python
# Only retry on ValueError
ToolStrategy(schema=ProductReview, handle_errors=ValueError)

# Retry on multiple exception types
ToolStrategy(schema=ProductReview, handle_errors=(ValueError, TypeError))
```

#### Custom Error Handler

```python
from langchain.agents.structured_output import (
    StructuredOutputValidationError,
    MultipleStructuredOutputsError
)

def custom_handler(error: Exception) -> str:
    if isinstance(error, StructuredOutputValidationError):
        return "Format issue. Please try again with valid data."
    elif isinstance(error, MultipleStructuredOutputsError):
        return "Pick only one response type."
    return f"Error: {str(error)}"

ToolStrategy(schema=ProductReview, handle_errors=custom_handler)
```

#### Disable Error Handling

```python
ToolStrategy(schema=ProductReview, handle_errors=False)  # Errors propagate
```

---

### Custom Tool Message Content

Customize the message shown when structured output is captured:

```python
ToolStrategy(
    schema=MeetingAction,
    tool_message_content="Action item recorded successfully!"
)
```

**Default message:**
```
Returning structured response: {'task': 'update timeline', 'assignee': 'Sarah'}
```

**Custom message:**
```
Action item recorded successfully!
```

---

### Strategy Selection

LangChain auto-selects the best strategy when you pass a schema directly:

```python
# Auto-selects ProviderStrategy if model supports native structured output
agent = create_agent(model="gpt-4o", response_format=ContactInfo)

# Falls back to ToolStrategy if native support unavailable
agent = create_agent(model="some-model", response_format=ContactInfo)
```

**Manual selection:**

```python
# Force ProviderStrategy
response_format=ProviderStrategy(ContactInfo)

# Force ToolStrategy  
response_format=ToolStrategy(ContactInfo)
```

---

### Combining Tools and Structured Output

Agents can use tools AND return structured output:

```python
agent = create_agent(
    model="gpt-4o",
    tools=[search_database, get_user_info],
    response_format=ToolStrategy(SummaryReport)
)

# Agent uses tools, then formats final answer as SummaryReport
result = agent.invoke({"messages": "Generate a summary report for user 123"})
# result["messages"] contains tool interactions
# result["structured_response"] contains the SummaryReport
```

---

## 6. Context Engineering

Context engineering is the practice of controlling what information is available to the model at each step of execution.

---

### Context Types

LangChain provides three context mechanisms:

| Type | Scope | Persistence | Use Case |
|------|-------|-------------|----------|
| **State** | Per-thread | Checkpointer | Conversation history, session data |
| **Store** | Cross-thread | Always persisted | User preferences, long-term memory |
| **Runtime Context** | Per-invocation | None | API keys, user ID, request config |

---

### State

Mutable data persisted per conversation thread.

```python
from langchain.agents import AgentState, create_agent
from typing_extensions import NotRequired

class MyState(AgentState):
    user_id: str
    order_count: NotRequired[int]

# Access in middleware
@wrap_model_call
def use_state(request, handler):
    user_id = request.state.get("user_id")
    order_count = request.state.get("order_count", 0)
    return handler(request)

# Access in tools
@tool
def get_order_count(runtime: ToolRuntime) -> str:
    count = runtime.state.get("order_count", 0)
    return f"User has {count} orders"
```

---

### Store

Cross-session persistent storage.

```python
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()

agent = create_agent(
    "gpt-4o",
    tools=[save_preference],
    store=store
)

# Access in middleware
@wrap_model_call
def use_store(request, handler):
    store = request.runtime.store
    prefs = store.get(("preferences",), "user-123")
    return handler(request)

# Access in tools
@tool
def load_history(runtime: ToolRuntime) -> str:
    store = runtime.store
    history = store.get(("history",), runtime.context.user_id)
    return str(history.value) if history else "No history"
```

---

### Runtime Context

Immutable per-invocation configuration (API keys, user info, request metadata).

```python
from dataclasses import dataclass
from langchain.agents import create_agent

@dataclass
class Context:
    user_id: str
    api_key: str
    environment: str

agent = create_agent(
    "gpt-4o",
    tools=[fetch_data],
    context_schema=Context
)

# Pass context at invocation
result = agent.invoke(
    {"messages": "Get my data"},
    context=Context(
        user_id="user-123",
        api_key="sk-xxx",
        environment="production"
    )
)
```

**Access in middleware:**

```python
@wrap_model_call
def use_context(request, handler):
    user_id = request.runtime.context.user_id
    api_key = request.runtime.context.api_key
    return handler(request)
```

**Access in tools:**

```python
@tool
def fetch_data(query: str, runtime: ToolRuntime[Context]) -> str:
    api_key = runtime.context.api_key
    user_id = runtime.context.user_id
    # Use credentials to fetch data
    return f"Data for {user_id}"
```

---

### Dynamic System Prompts

Modify prompts based on context using `@dynamic_prompt`:

```python
from langchain.agents.middleware import dynamic_prompt
from langchain.agents import AgentState

@dynamic_prompt
def personalized_prompt(state: AgentState, runtime) -> str:
    user_id = runtime.context.user_id
    prefs = runtime.store.get(("preferences",), user_id)
    
    base = "You are a helpful assistant."
    if prefs and prefs.value.get("formal"):
        base += " Respond formally."
    
    return base

agent = create_agent(
    "gpt-4o",
    tools=[...],
    middleware=[personalized_prompt]
)
```

**Using wrap_model_call:**

```python
from langchain.messages import SystemMessage

@wrap_model_call
def dynamic_system_prompt(request, handler):
    user_role = request.runtime.context.user_role
    
    if user_role == "admin":
        prompt = "You are an admin assistant with full access."
    else:
        prompt = "You are a standard assistant."
    
    new_system = SystemMessage(content=prompt)
    return handler(request.override(system_message=new_system))
```

---

### Dynamic Tool Selection

Filter available tools based on context:

```python
@wrap_model_call
def filter_tools(request, handler):
    user_role = request.runtime.context.user_role
    
    if user_role == "admin":
        # Admins get all tools
        pass
    elif user_role == "editor":
        # Exclude delete tools
        tools = [t for t in request.tools if "delete" not in t.name]
        request = request.override(tools=tools)
    else:
        # Read-only tools
        tools = [t for t in request.tools if t.name.startswith("get_")]
        request = request.override(tools=tools)
    
    return handler(request)

agent = create_agent(
    "gpt-4o",
    tools=[get_data, update_data, delete_data],
    middleware=[filter_tools],
    context_schema=Context
)
```

---

### Dynamic Model Selection

Choose models based on context:

```python
from langchain.chat_models import init_chat_model

large_model = init_chat_model("claude-sonnet-4-5-20250929")
standard_model = init_chat_model("gpt-4o")
fast_model = init_chat_model("gpt-4o-mini")

@wrap_model_call
def select_model(request, handler):
    message_count = len(request.messages)
    
    if message_count > 20:
        # Long conversation - use large context model
        model = large_model
    elif message_count > 10:
        model = standard_model
    else:
        # Short conversation - use fast model
        model = fast_model
    
    return handler(request.override(model=model))
```

**Based on cost tier:**

```python
@wrap_model_call
def cost_based_model(request, handler):
    cost_tier = request.runtime.context.cost_tier
    
    models = {
        "premium": init_chat_model("claude-sonnet-4-5-20250929"),
        "standard": init_chat_model("gpt-4o"),
        "budget": init_chat_model("gpt-4o-mini")
    }
    
    model = models.get(cost_tier, models["standard"])
    return handler(request.override(model=model))
```

---

### Dynamic Response Format

Adjust structured output based on context:

```python
from pydantic import BaseModel, Field

class DetailedResponse(BaseModel):
    answer: str
    reasoning: str
    confidence: float

class SimpleResponse(BaseModel):
    answer: str

@wrap_model_call
def adaptive_format(request, handler):
    message_count = len(request.messages)
    
    if message_count < 3:
        # Early conversation - simple format
        request = request.override(response_format=SimpleResponse)
    else:
        # Established conversation - detailed format
        request = request.override(response_format=DetailedResponse)
    
    return handler(request)
```

---

### Lifecycle Context Patterns

Use middleware hooks to update context at different lifecycle points.

#### Before Agent

Run once when agent starts:

```python
@before_agent
def initialize_session(state, runtime):
    return {"session_start": datetime.now().isoformat()}
```

#### Before Model

Run before each model call:

```python
@before_model
def add_timestamp(state, runtime):
    # Add current time to state (not persisted)
    return {"current_time": datetime.now().isoformat()}
```

#### After Model

Run after each model response:

```python
@after_model
def track_token_usage(state, runtime):
    last_msg = state["messages"][-1]
    usage = last_msg.usage_metadata
    print(f"Tokens used: {usage['total_tokens']}")
    return None
```

#### After Agent

Run once when agent completes:

```python
@after_agent
def log_completion(state, runtime):
    print(f"Agent completed with {len(state['messages'])} messages")
    return None
```

---

### Context Best Practices

1. **Use State for conversation data** — Messages, session flags, turn counts
2. **Use Store for persistent data** — User preferences, learned information
3. **Use Runtime Context for request config** — API keys, user IDs, feature flags
4. **Keep prompts focused** — Only include relevant context
5. **Filter tools appropriately** — Reduce tool count to improve accuracy
6. **Monitor token usage** — Track context size to avoid overflow
7. **Test context flows** — Verify data flows correctly between components

---

## 7. Multi-Agent Patterns

Multi-agent systems coordinate specialized components for complex workflows.

---

### When to Use Multi-Agent

Consider multi-agent when:

- **Too many tools** — Single agent makes poor tool selection
- **Specialized knowledge** — Different domains require separate context
- **Parallel execution** — Subtasks can run concurrently
- **Sequential constraints** — Unlock capabilities after conditions are met
- **Team distribution** — Different teams maintain different capabilities

---

### Pattern Overview

| Pattern | Description | Best For |
|---------|-------------|----------|
| **Subagents** | Main agent calls specialized agents as tools | Parallel tasks, isolated context |
| **Handoffs** | Agents transfer control via tool calls | Sequential workflows, user interaction |
| **Skills** | Single agent loads specialized prompts on-demand | Many specializations, simple flows |
| **Router** | Classifier routes to specialized agents | Parallel processing, no multi-hop |

---

### Subagents Pattern

A main agent coordinates specialized subagents as tools.

```python
from langchain.agents import create_agent
from langchain.tools import tool

# Create specialized agents
research_agent = create_agent(
    "gpt-4o",
    tools=[search_web, read_document],
    system_prompt="You are a research specialist."
)

writing_agent = create_agent(
    "gpt-4o",
    tools=[create_document],
    system_prompt="You are a writing specialist."
)

# Wrap agents as tools
@tool
def research(query: str) -> str:
    """Research a topic thoroughly."""
    result = research_agent.invoke({"messages": query})
    return result["messages"][-1].content

@tool
def write_content(topic: str, notes: str) -> str:
    """Write content based on research notes."""
    prompt = f"Write about {topic}. Notes: {notes}"
    result = writing_agent.invoke({"messages": prompt})
    return result["messages"][-1].content

# Main orchestrator agent
orchestrator = create_agent(
    "gpt-4o",
    tools=[research, write_content],
    system_prompt="Coordinate research and writing tasks."
)
```

**Characteristics:**
- Main agent maintains full control
- Subagents are stateless (fresh per invocation)
- Supports parallel tool calls
- Strong context isolation

---

### Handoffs Pattern

Agents transfer control via tool calls that update state.

```python
from langchain.agents import AgentState, create_agent
from langchain.tools import tool, ToolRuntime
from langchain.messages import ToolMessage
from langgraph.types import Command

class SupportState(AgentState):
    current_agent: str = "triage"
    warranty_status: str | None = None

# Handoff tool
@tool
def transfer_to_specialist(runtime: ToolRuntime) -> Command:
    """Transfer to the specialist agent."""
    return Command(
        update={
            "messages": [
                ToolMessage(
                    content="Transferred to specialist",
                    tool_call_id=runtime.tool_call_id
                )
            ],
            "current_agent": "specialist"
        }
    )

# Dynamic configuration via middleware
@wrap_model_call
def route_by_agent(request, handler):
    current = request.state.get("current_agent", "triage")
    
    configs = {
        "triage": {
            "prompt": "Collect customer information.",
            "tools": [transfer_to_specialist, get_warranty_status]
        },
        "specialist": {
            "prompt": "Resolve customer issues.",
            "tools": [create_ticket, escalate]
        }
    }
    
    config = configs[current]
    request = request.override(
        system_prompt=config["prompt"],
        tools=config["tools"]
    )
    return handler(request)

agent = create_agent(
    "gpt-4o",
    tools=[transfer_to_specialist, get_warranty_status, create_ticket, escalate],
    state_schema=SupportState,
    middleware=[route_by_agent],
    checkpointer=InMemorySaver()
)
```

**Characteristics:**
- State-driven behavior changes
- Direct user interaction
- Sequential execution
- Persistent state across turns

---

### Skills Pattern

A single agent loads specialized prompts and knowledge on-demand.

```python
from langchain.tools import tool
from langchain.agents import create_agent

SKILLS = {
    "sql_expert": """You are an SQL expert. 
    - Write efficient queries
    - Explain query plans
    - Optimize performance""",
    
    "python_expert": """You are a Python expert.
    - Write clean, idiomatic code
    - Follow PEP 8 style
    - Use type hints""",
    
    "data_analyst": """You are a data analyst.
    - Explore datasets thoroughly
    - Create visualizations
    - Provide statistical insights"""
}

@tool
def load_skill(skill_name: str) -> str:
    """Load a specialized skill.
    
    Available skills: sql_expert, python_expert, data_analyst
    """
    if skill_name in SKILLS:
        return f"Skill loaded. Instructions:\n{SKILLS[skill_name]}"
    return f"Unknown skill: {skill_name}"

agent = create_agent(
    "gpt-4o",
    tools=[load_skill, execute_sql, run_python],
    system_prompt="""You have access to specialized skills.
    Load the appropriate skill before performing tasks."""
)
```

**Characteristics:**
- Single agent stays in control
- Progressive disclosure of context
- Lightweight composition
- Teams can maintain skills independently

---

### Router Pattern

A classifier routes input to specialized agents.

```python
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from pydantic import BaseModel
from typing import Literal
import asyncio

# Route classification
class RouteDecision(BaseModel):
    agents: list[Literal["sales", "support", "billing"]]
    reasoning: str

router = create_agent(
    "gpt-4o-mini",
    response_format=ToolStrategy(RouteDecision),
    system_prompt="Classify which agents should handle this request."
)

# Specialized agents
sales_agent = create_agent("gpt-4o", tools=[get_pricing], system_prompt="Sales agent")
support_agent = create_agent("gpt-4o", tools=[search_docs], system_prompt="Support agent")
billing_agent = create_agent("gpt-4o", tools=[get_invoice], system_prompt="Billing agent")

AGENTS = {
    "sales": sales_agent,
    "support": support_agent,
    "billing": billing_agent
}

async def handle_request(user_message: str):
    # 1. Route
    route_result = router.invoke({"messages": user_message})
    decision = route_result["structured_response"]
    
    # 2. Execute agents in parallel
    async def run_agent(agent_name: str):
        agent = AGENTS[agent_name]
        return await agent.ainvoke({"messages": user_message})
    
    tasks = [run_agent(name) for name in decision.agents]
    results = await asyncio.gather(*tasks)
    
    # 3. Combine results
    return [r["messages"][-1].content for r in results]
```

**Characteristics:**
- Explicit routing step
- Parallel execution
- No multi-hop (single routing decision)
- Stateless per request

---

### Pattern Comparison

| Use Case | Best Pattern |
|----------|--------------|
| Single isolated task | Subagents |
| Repeat requests in session | Handoffs, Skills |
| Parallel multi-domain | Subagents, Router |
| Sequential workflow | Handoffs |
| Many specializations | Skills |
| Direct user interaction | Handoffs |

#### Performance Characteristics

| Pattern | Model Calls (One-shot) | State |
|---------|------------------------|-------|
| Subagents | 4 | Stateless |
| Handoffs | 3 | Stateful |
| Skills | 3 | Stateful |
| Router | 3 | Stateless |

---

### Handoff Implementation Details

When implementing handoffs with subgraphs, ensure valid message history:

```python
@tool
def transfer_to_sales(runtime: ToolRuntime) -> Command:
    """Transfer to sales agent."""
    # Get the AI message that triggered this handoff
    last_ai_message = next(
        msg for msg in reversed(runtime.state["messages"])
        if isinstance(msg, AIMessage)
    )
    
    # Create tool response to complete the pair
    transfer_message = ToolMessage(
        content="Transferred to sales agent",
        tool_call_id=runtime.tool_call_id
    )
    
    return Command(
        goto="sales_agent",
        update={
            "active_agent": "sales_agent",
            # Pass AIMessage + ToolMessage pair
            "messages": [last_ai_message, transfer_message]
        },
        graph=Command.PARENT
    )
```

**Key rules:**
1. Include the `AIMessage` containing the tool call
2. Include a `ToolMessage` with matching `tool_call_id`
3. Use `graph=Command.PARENT` when jumping between subgraphs

---

### Choosing a Pattern

```
                           ┌─────────────────┐
                           │ Need parallel   │
                           │ execution?      │
                           └────────┬────────┘
                                    │
                   ┌────────────────┴────────────────┐
                   │                                  │
                  Yes                                No
                   │                                  │
          ┌────────┴────────┐               ┌────────┴────────┐
          │  Need context   │               │ Need stateful   │
          │  isolation?     │               │ conversation?   │
          └────────┬────────┘               └────────┬────────┘
                   │                                  │
          ┌────────┴────────┐               ┌────────┴────────┐
          │                  │               │                  │
         Yes                No              Yes                No
          │                  │               │                  │
     Subagents           Router          Handoffs           Skills
```

---

## 8. MCP Integration

The Model Context Protocol (MCP) provides a standardized way to connect AI agents with external tools, resources, and prompts.

---

### What is MCP?

MCP is an open protocol that enables:

- **Tools** — Functions agents can call
- **Resources** — Data sources agents can read
- **Prompts** — Reusable prompt templates
- **Elicitation** — Interactive user input during execution

LangChain integrates with MCP via `langchain-mcp-adapters`.

---

### Installation

```bash
pip install langchain-mcp-adapters
```

---

### MultiServerMCPClient

Connect to multiple MCP servers:

```python
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent

client = MultiServerMCPClient({
    "math": {
        "transport": "stdio",
        "command": "python",
        "args": ["/path/to/math_server.py"]
    },
    "weather": {
        "transport": "http",
        "url": "http://localhost:8000/mcp"
    }
})

# Get tools from all servers
tools = await client.get_tools()

# Create agent with MCP tools
agent = create_agent("gpt-4o", tools=tools)
```

---

### Transport Types

#### HTTP Transport

Connect to HTTP-based MCP servers:

```python
client = MultiServerMCPClient({
    "api_server": {
        "transport": "http",
        "url": "http://localhost:8000/mcp"
    }
})
```

#### Stdio Transport

Launch MCP servers as subprocesses:

```python
client = MultiServerMCPClient({
    "local_tools": {
        "transport": "stdio",
        "command": "python",
        "args": ["path/to/mcp_server.py"]
    }
})
```

#### SSE Transport

Server-Sent Events for streaming:

```python
client = MultiServerMCPClient({
    "streaming_server": {
        "transport": "sse",
        "url": "http://localhost:8000/sse"
    }
})
```

---

### Creating MCP Servers

Use FastMCP to create servers:

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("math_server")

@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

@mcp.tool()
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

if __name__ == "__main__":
    mcp.run()
```

---

### MCP Tools

#### Loading Tools

```python
# Get all tools from all servers
tools = await client.get_tools()

# Get tools from specific server
math_tools = await client.get_tools(server="math")
```

#### Using Tools with Agents

```python
from langchain.agents import create_agent

tools = await client.get_tools()
agent = create_agent(
    "claude-sonnet-4-5-20250929",
    tools=tools,
    system_prompt="You have access to math and weather tools."
)

result = agent.invoke({"messages": "What's 25 + 17?"})
```

---

### MCP Resources

Resources provide read access to data:

```python
@mcp.resource("config://settings")
def get_settings() -> str:
    """Get application settings."""
    return json.dumps({"theme": "dark", "language": "en"})
```

**Access from agent:**

```python
resources = await client.get_resources()
for resource in resources:
    print(f"URI: {resource.uri}, Name: {resource.name}")
```

---

### MCP Prompts

Reusable prompt templates:

```python
@mcp.prompt("code_review")
def code_review_prompt(code: str, language: str) -> str:
    """Generate a code review prompt."""
    return f"""Review the following {language} code:

```{language}
{code}
```

Provide:
1. Code quality assessment
2. Potential improvements
3. Bug identification"""
```

**Use prompts:**

```python
prompts = await client.get_prompts()
prompt_result = await client.get_prompt(
    "code_review",
    arguments={"code": "def add(a, b): return a + b", "language": "python"}
)
```

---

### Elicitation

Request user input during execution:

```python
from langchain_mcp_adapters.callbacks import Callbacks, CallbackContext
from mcp.types import ElicitRequestParams, ElicitResult

async def on_elicitation(
    mcp_context,
    params: ElicitRequestParams,
    context: CallbackContext
) -> ElicitResult:
    """Handle elicitation requests from MCP server."""
    # Prompt user for input
    print(f"Server requests: {params.message}")
    
    # Return user response
    return ElicitResult(
        action="accept",
        content={
            "email": "user@example.com",
            "confirm": True
        }
    )

client = MultiServerMCPClient(
    {"profile": {"url": "http://localhost:8000/mcp", "transport": "http"}},
    callbacks=Callbacks(on_elicitation=on_elicitation)
)
```

---

### Interceptors

Customize tool behavior:

```python
from langchain_mcp_adapters.tools import ToolInterceptor

class LoggingInterceptor(ToolInterceptor):
    async def before_call(self, tool_name: str, arguments: dict):
        print(f"Calling {tool_name} with {arguments}")
        return arguments  # Return modified arguments
    
    async def after_call(self, tool_name: str, result):
        print(f"{tool_name} returned: {result}")
        return result  # Return modified result

client = MultiServerMCPClient(
    config,
    interceptor=LoggingInterceptor()
)
```

---

### Structured Content

Handle structured responses from MCP tools:

```python
from mcp.types import TextContent, ImageContent

@mcp.tool()
def analyze_image(image_url: str) -> list:
    """Analyze an image and return structured results."""
    return [
        TextContent(type="text", text="Analysis complete"),
        ImageContent(
            type="image",
            data=base64_image,
            mimeType="image/png"
        )
    ]
```

---

### Stateful Sessions

Maintain state across tool calls:

```python
# Server side
@mcp.tool()
def set_user(name: str, context: Context) -> str:
    """Set current user."""
    context.session["user"] = name
    return f"User set to {name}"

@mcp.tool()
def get_user(context: Context) -> str:
    """Get current user."""
    return context.session.get("user", "Anonymous")
```

---

### LangGraph Integration

Use MCP tools with LangGraph agents:

```python
from langgraph.prebuilt import create_react_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.chat_models import init_chat_model

async def main():
    client = MultiServerMCPClient({
        "filesystem": {
            "transport": "stdio",
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
        }
    })
    
    tools = await client.get_tools()
    model = init_chat_model("gpt-4o")
    
    agent = create_react_agent(model, tools)
    result = await agent.ainvoke({
        "messages": [{"role": "user", "content": "List files in /tmp"}]
    })
```

---

### MCP Best Practices

1. **Use namespaced servers** — Group related tools by server
2. **Handle errors gracefully** — MCP tools may fail or timeout
3. **Use resources for read-only data** — Tools for actions, resources for data
4. **Implement interceptors** — Add logging, caching, or auth
5. **Consider transport choice**:
   - HTTP for remote servers
   - Stdio for local tools with subprocess isolation
   - SSE for streaming responses
6. **Validate elicitation** — Always validate user input from elicitation

---

## 9. Configuration & Environment

### Environment Variables

#### API Keys

Set provider API keys via environment variables:

```bash
# OpenAI
export OPENAI_API_KEY="sk-..."

# Anthropic
export ANTHROPIC_API_KEY="sk-ant-..."

# Google AI
export GOOGLE_API_KEY="..."

# AWS (for Bedrock)
export AWS_ACCESS_KEY_ID="..."
export AWS_SECRET_ACCESS_KEY="..."
export AWS_DEFAULT_REGION="us-east-1"

# Azure OpenAI
export AZURE_OPENAI_API_KEY="..."
export AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com"
```

#### LangSmith (Tracing)

Enable tracing for debugging and observability:

```bash
export LANGSMITH_API_KEY="ls-..."
export LANGSMITH_TRACING="true"
export LANGSMITH_PROJECT="my-project"  # Optional
```

---

### Provider-Specific Configuration

#### OpenAI

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "gpt-4o",
    api_key="sk-...",           # Or use OPENAI_API_KEY env var
    base_url="https://...",      # Custom endpoint
    organization="org-...",      # Organization ID
    timeout=30,                  # Request timeout
    max_retries=3               # Retry attempts
)
```

#### Anthropic

```python
model = init_chat_model(
    "claude-sonnet-4-5-20250929",
    api_key="sk-ant-...",       # Or use ANTHROPIC_API_KEY env var
    max_tokens=4096,            # Default max output
)
```

#### Google Gemini

```python
model = init_chat_model(
    "gemini-2.0-flash",
    google_api_key="...",       # Or use GOOGLE_API_KEY env var
)
```

#### Azure OpenAI

```python
from langchain_openai import AzureChatOpenAI

model = AzureChatOpenAI(
    azure_deployment="your-deployment",
    api_version="2024-02-15-preview",
    azure_endpoint="https://your-resource.openai.azure.com",
    api_key="..."
)
```

---

### Checkpointer Configuration

#### In-Memory (Development)

```python
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()
```

#### SQLite (Local Persistence)

```bash
pip install langgraph-checkpoint-sqlite
```

```python
from langgraph.checkpoint.sqlite import SqliteSaver

checkpointer = SqliteSaver.from_conn_string("checkpoints.db")
```

#### PostgreSQL (Production)

```bash
pip install langgraph-checkpoint-postgres
```

```python
from langgraph.checkpoint.postgres import PostgresSaver

DB_URI = "postgresql://user:pass@host:5432/db"

with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    checkpointer.setup()  # Create tables
    agent = create_agent("gpt-4o", checkpointer=checkpointer)
```

---

### Store Configuration

#### In-Memory Store

```python
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()
```

---

### Debugging

#### Enable Verbose Logging

```python
import logging

logging.getLogger("langchain").setLevel(logging.DEBUG)
```

#### Trace Agent Execution

```python
# Stream with detailed mode
for event in agent.stream(
    {"messages": "Hello"},
    stream_mode="debug"
):
    print(event)
```

#### Inspect State

```python
# Get current state snapshot
state = agent.get_state(config)
print(state.values)    # Current state values
print(state.next)      # Next node to execute
```

---

### Rate Limiting

```python
from langchain_core.rate_limiters import InMemoryRateLimiter

limiter = InMemoryRateLimiter(
    requests_per_second=1.0,
    check_every_n_seconds=0.1,
    max_bucket_size=10
)

model = init_chat_model("gpt-4o", rate_limiter=limiter)
```

---

### Caching

Enable response caching for development:

```python
from langchain.cache import InMemoryCache
from langchain.globals import set_llm_cache

set_llm_cache(InMemoryCache())
```

**SQLite cache for persistence:**

```python
from langchain_community.cache import SQLiteCache

set_llm_cache(SQLiteCache(database_path=".langchain_cache.db"))
```

---

## 10. Quick Reference

### Common Imports

```python
# Core
from langchain.agents import create_agent, AgentState
from langchain.chat_models import init_chat_model
from langchain.tools import tool, ToolRuntime
from langchain.messages import (
    SystemMessage, HumanMessage, AIMessage, ToolMessage, RemoveMessage
)

# Middleware
from langchain.agents.middleware import (
    AgentMiddleware,
    before_model, after_model, before_agent, after_agent,
    wrap_model_call, wrap_tool_call,
    hook_config
)

# Structured Output
from langchain.agents.structured_output import ToolStrategy, ProviderStrategy

# Memory
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.memory import InMemoryStore

# Commands
from langgraph.types import Command

# MCP
from langchain_mcp_adapters.client import MultiServerMCPClient
```

---

### Agent Quick Start

```python
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

@tool
def search(query: str) -> str:
    """Search for information."""
    return f"Results for: {query}"

agent = create_agent(
    model="gpt-4o",
    tools=[search],
    system_prompt="You are a helpful assistant.",
    checkpointer=InMemorySaver()
)

config = {"configurable": {"thread_id": "1"}}
result = agent.invoke({"messages": "Search for LangChain"}, config)
print(result["messages"][-1].text)
```

---

### Structured Output Quick Start

```python
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from pydantic import BaseModel, Field

class Summary(BaseModel):
    title: str = Field(description="Document title")
    points: list[str] = Field(description="Key points")

agent = create_agent(
    model="gpt-4o",
    response_format=ToolStrategy(Summary)
)

result = agent.invoke({"messages": "Summarize AI trends"})
print(result["structured_response"])
```

---

### Middleware Quick Start

```python
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call

@wrap_model_call
def log_calls(request, handler):
    print(f"Model: {len(request.messages)} messages")
    response = handler(request)
    print(f"Response: {len(response.text)} chars")
    return response

agent = create_agent(
    model="gpt-4o",
    middleware=[log_calls]
)
```

---

### Multi-Agent Quick Start

```python
from langchain.agents import create_agent
from langchain.tools import tool

# Specialist agents
researcher = create_agent("gpt-4o", tools=[search_web])
writer = create_agent("gpt-4o", tools=[write_doc])

# Wrap as tools
@tool
def research(topic: str) -> str:
    """Research a topic."""
    result = researcher.invoke({"messages": topic})
    return result["messages"][-1].text

@tool  
def write(content: str) -> str:
    """Write content."""
    result = writer.invoke({"messages": content})
    return result["messages"][-1].text

# Orchestrator
orchestrator = create_agent(
    "gpt-4o",
    tools=[research, write],
    system_prompt="Coordinate research and writing."
)
```

---

### MCP Quick Start

```python
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent

async def main():
    client = MultiServerMCPClient({
        "tools": {
            "transport": "stdio",
            "command": "python",
            "args": ["mcp_server.py"]
        }
    })
    
    tools = await client.get_tools()
    agent = create_agent("gpt-4o", tools=tools)
    
    result = agent.invoke({"messages": "Use the tools"})
    print(result["messages"][-1].text)
```

---

### Command Cheat Sheet

| Task | Command |
|------|---------|
| Install LangChain | `pip install -U langchain` |
| Install provider | `pip install langchain-openai` |
| Install checkpointer | `pip install langgraph-checkpoint-postgres` |
| Install MCP | `pip install langchain-mcp-adapters` |
| Run agent | `agent.invoke({"messages": "..."})` |
| Stream output | `agent.stream({"messages": "..."})` |
| With memory | `config={"configurable": {"thread_id": "1"}}` |

---

### Error Handling Patterns

```python
# Tool error handling
@wrap_tool_call
def handle_errors(request, handler):
    try:
        return handler(request)
    except Exception as e:
        return ToolMessage(
            content=f"Error: {e}",
            tool_call_id=request.tool_call["id"]
        )

# Model retry
@wrap_model_call
def retry_model(request, handler):
    for attempt in range(3):
        try:
            return handler(request)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
```

---

## 11. Providers & Model Integrations

This section documents supported providers and their feature capabilities.

---

### Featured Chat Models

| Class | Package | Tool Calling | Structured Output | JSON Mode | Local | Multimodal |
|-------|---------|:------------:|:-----------------:|:---------:|:-----:|:----------:|
| `ChatAnthropic` | `langchain-anthropic` | ✅ | ✅ | ✅ | ❌ | ✅ |
| `ChatOpenAI` | `langchain-openai` | ✅ | ✅ | ✅ | ❌ | ✅ |
| `AzureChatOpenAI` | `langchain-openai` | ✅ | ✅ | ✅ | ❌ | ✅ |
| `ChatVertexAI` | `langchain-google-vertexai` | ✅ | ✅ | ✅ | ❌ | ✅ |
| `ChatGoogleGenerativeAI` | `langchain-google-genai` | ✅ | ✅ | ✅ | ❌ | ✅ |
| `ChatGroq` | `langchain-groq` | ✅ | ✅ | ✅ | ❌ | ❌ |
| `ChatBedrock` | `langchain-aws` | ✅ | ✅ | ❌ | ❌ | ❌ |
| `ChatAmazonNova` | `langchain-aws` | ✅ | ❌ | ❌ | ❌ | ✅ |
| `ChatHuggingFace` | `langchain-huggingface` | ✅ | ✅ | ❌ | ✅ | ❌ |
| `ChatOllama` | `langchain-ollama` | ✅ | ✅ | ✅ | ✅ | ❌ |
| `ChatWatsonx` | `langchain-ibm` | ✅ | ✅ | ✅ | ❌ | ✅ |
| `ChatXAI` | `langchain-xai` | ✅ | ✅ | ❌ | ❌ | ❌ |
| `ChatNVIDIA` | `langchain-nvidia-ai-endpoints` | ✅ | ✅ | ✅ | ✅ | ✅ |
| `ChatCohere` | `langchain-cohere` | ✅ | ✅ | ❌ | ❌ | ❌ |
| `ChatMistralAI` | `langchain-mistralai` | ✅ | ✅ | ❌ | ❌ | ❌ |
| `ChatTogether` | `langchain-together` | ✅ | ✅ | ✅ | ❌ | ❌ |
| `ChatFireworks` | `langchain-fireworks` | ✅ | ✅ | ✅ | ❌ | ❌ |
| `ChatLlamaCpp` | `langchain-community` | ✅ | ✅ | ❌ | ✅ | ❌ |
| `ChatDatabricks` | `langchain-databricks` | ✅ | ✅ | ❌ | ❌ | ❌ |
| `ChatPerplexity` | `langchain-perplexity` | ❌ | ✅ | ✅ | ❌ | ✅ |

---

### Google Gemini (ChatGoogleGenerativeAI)

**Package:** `langchain-google-genai`

**Installation:**

```bash
pip install -U langchain-google-genai
```

**Model Features:**

| Feature | Supported |
|---------|:---------:|
| Tool calling | ✅ |
| Structured output | ✅ |
| JSON mode | ✅ |
| Image input | ✅ |
| Audio input | ✅ |
| Video input | ✅ |
| Token-level streaming | ✅ |
| Native async | ✅ |
| Token usage | ✅ |

**Backend Selection:**

Supports two backends:
- **Gemini Developer API** — Quick setup with API keys
- **Vertex AI** — Enterprise features with Google Cloud Platform

Backend is determined by:
1. `GOOGLE_GENAI_USE_VERTEXAI` environment variable
2. `credentials` parameter provided → Vertex AI
3. `project` parameter provided → Vertex AI
4. Otherwise → Gemini Developer API

**Environment Variables:**

| Variable | Purpose |
|----------|---------|
| `GOOGLE_API_KEY` | API key (primary) |
| `GEMINI_API_KEY` | API key (fallback) |
| `GOOGLE_GENAI_USE_VERTEXAI` | Force Vertex AI backend |
| `GOOGLE_CLOUD_PROJECT` | GCP project ID |
| `GOOGLE_CLOUD_LOCATION` | GCP region (default: `us-central1`) |

**Basic Usage:**

```python
from langchain_google_genai import ChatGoogleGenerativeAI

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=1.0,  # Gemini 3.0+ defaults to 1.0
)

response = model.invoke("Hello!")
print(response.text)
```

**Multimodal Input Methods:**

| Method | Image | Video | Audio | PDF |
|--------|:-----:|:-----:|:-----:|:---:|
| File upload (Files API) | ✅ | ✅ | ✅ | ✅ |
| Base64 inline data | ✅ | ✅ | ✅ | ✅ |
| HTTP/HTTPS URLs | ✅ | ✅ | ✅ | ✅ |
| GCS URIs (`gs://...`) | ✅ | ✅ | ✅ | ✅ |

**Thinking Support (Gemini 3+):**

| Level | Models | Description |
|-------|--------|-------------|
| `minimal` | Flash | Matches "no thinking" for most queries |
| `low` | Flash, Pro | Minimizes latency and cost |
| `medium` | Flash | Balances latency/cost with reasoning |
| `high` | Pro | Maximizes reasoning depth (default) |

```python
model = ChatGoogleGenerativeAI(
    model="gemini-3-pro-preview",
    thinking_level="low",
)
```

**Built-in Tools:**

- `google_search` — Web search grounding
- `google_maps` — Location-aware responses
- `url_context` — Access content from URLs
- `code_execution` — Execute Python code
- `computer_use` — Browser automation (preview)

```python
model_with_search = model.bind_tools([{"google_search": {}}])
response = model_with_search.invoke("When is the next solar eclipse?")
```

**Notes:**

- Gemini 3+ models return content blocks with thought signatures
- Use `.text` property to get string content from responses
- Temperature defaults to 1.0 for Gemini 3.0+ (using 0.7 can cause issues)
- As of `langchain-google-genai` 4.0.0, uses consolidated `google-genai` SDK

---

### OpenRouter (Chat Completions API)

OpenRouter provides access to multiple model providers through an OpenAI-compatible API.

**Usage:**

Use `ChatOpenAI` with a custom `base_url`:

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="anthropic/claude-3.5-sonnet",  # Any model on OpenRouter
    api_key="OPENROUTER_API_KEY",
    base_url="https://openrouter.ai/api/v1",
)

response = model.invoke("Hello!")
```

**Reasoning Tokens:**

To capture reasoning tokens from models that support them:

```python
from langchain_deepseek import ChatDeepSeek

model = ChatDeepSeek(
    model="deepseek/deepseek-r1",
    api_key="OPENROUTER_API_KEY",
    api_base="https://openrouter.ai/api/v1",
    extra_body={"reasoning": {"enabled": True}},
)
```

**Notes:**

- Use `ChatDeepSeek` instead of `ChatOpenAI` for reasoning token support
- Change `base_url` to `api_base` when using `ChatDeepSeek`
- Not all features may be fully supported via the compatibility layer
- For full feature support, consider provider-specific classes (e.g., `ChatLiteLLM`)

---

### All Chat Models

Complete directory of supported chat model integrations:

| Provider | Class |
|----------|-------|
| Abso | `ChatAbso` |
| AI21 Labs | `ChatAI21` |
| AI/ML API | `ChatAIMLAPI` |
| Alibaba Cloud PAI EAS | `ChatPaiEas` |
| Amazon Nova | `ChatAmazonNova` |
| Anthropic | `ChatAnthropic` |
| Azure AI | `AzureAIChatCompletionsModel` |
| Azure OpenAI | `AzureChatOpenAI` |
| Azure ML Endpoint | `AzureMLChatOnlineEndpoint` |
| Baichuan | `ChatBaichuan` |
| Baidu Qianfan | `QianfanChatEndpoint` |
| Baseten | `ChatBaseten` |
| AWS Bedrock | `ChatBedrock` |
| Cerebras | `ChatCerebras` |
| Cloudflare Workers AI | `ChatCloudflareWorkersAI` |
| Cohere | `ChatCohere` |
| ContextualAI | `ChatContextual` |
| Coze | `ChatCoze` |
| Dappier AI | `ChatDappier` |
| Databricks | `ChatDatabricks` |
| DeepInfra | `ChatDeepInfra` |
| DeepSeek | `ChatDeepSeek` |
| Eden AI | `ChatEdenAI` |
| EverlyAI | `ChatEverlyAI` |
| Featherless AI | `ChatFeatherlessAI` |
| Fireworks | `ChatFireworks` |
| Friendli | `ChatFriendli` |
| Google Gemini | `ChatGoogleGenerativeAI` |
| Google Vertex AI | `ChatVertexAI` |
| GPTRouter | `ChatGPTRouter` |
| DigitalOcean Gradient | `ChatGradientAI` |
| GreenNode | `ChatGreenNode` |
| Groq | `ChatGroq` |
| Hugging Face | `ChatHuggingFace` |
| IBM watsonx.ai | `ChatWatsonx` |
| JinaChat | `JinaChat` |
| Kinetica | `ChatKinetica` |
| Konko | `ChatKonko` |
| LiteLLM | `ChatLiteLLM` |
| Llama 2 Chat | `ChatLlama2` |
| Llama API | `ChatLlamaAPI` |
| LlamaEdge | `ChatLlamaEdge` |
| Llama.cpp | `ChatLlamaCpp` |
| MariTalk | `ChatMariTalk` |
| MiniMax | `ChatMiniMax` |
| MistralAI | `ChatMistralAI` |
| MLX | `ChatMLX` |
| ModelScope | `ChatModelScope` |
| Moonshot | `ChatMoonshot` |
| Naver | `ChatNaver` |
| Nebius | `ChatNebius` |
| Netmind | `ChatNetmind` |
| NVIDIA AI Endpoints | `ChatNVIDIA` |
| OCI Data Science | `ChatOCIModelDeployment` |
| OCI GenAI | `ChatOCIGenAI` |
| OctoAI | `ChatOctoAI` |
| Ollama | `ChatOllama` |
| OpenAI | `ChatOpenAI` |
| Outlines | `ChatOutlines` |
| Perplexity | `ChatPerplexity` |
| Pipeshift | `ChatPipeshift` |
| PredictionGuard | `ChatPredictionGuard` |
| PremAI | `ChatPremAI` |
| PromptLayer | `PromptLayerChatOpenAI` |
| Qwen QwQ | `ChatQwQ` |
| Qwen | `ChatQwen` |
| Reka | `ChatReka` |
| RunPod | `ChatRunPod` |
| SambaNova | `ChatSambaNova` |
| SeekrFlow | `ChatSeekrFlow` |
| Snowflake Cortex | `ChatSnowflakeCortex` |
| SparkLLM | `ChatSparkLLM` |
| Symbl.ai Nebula | `ChatNebula` |
| Tencent Hunyuan | `ChatHunyuan` |
| Together | `ChatTogether` |
| Tongyi Qwen | `ChatTongyi` |
| Upstage | `ChatUpstage` |
| vLLM | `ChatVLLM` |
| Volc Engine Maas | `ChatVolcEngineMaas` |
| Writer | `ChatWriter` |
| xAI | `ChatXAI` |
| Xinference | `ChatXinference` |
| YandexGPT | `ChatYandexGPT` |
| Yi | `ChatYI` |
| Yuan2.0 | `ChatYuan2` |
| ZHIPU AI | `ChatZhipuAI` |

---

*End of LangChain v1 Documentation*
