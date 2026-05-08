/**
 * Curated OpenRouter model catalog for the FHE-Assistant model picker.
 *
 * Each entry's ``id`` is the ``openrouter:<provider>/<model>`` string passed
 * straight through to the agent runtime via ``CHEHAB_AGENT_MODEL`` semantics.
 * Edit this list freely — the picker also accepts a free-text custom string
 * for anything not catalogued here.
 *
 * The ``thinking`` flag is a hint, not a contract. Some models surface a
 * reasoning trace via the ``thinking`` SSE event; others run reasoning
 * internally and emit only the final answer. The UI shows a "Thinking model"
 * badge dynamically when a thinking delta actually arrives, so this flag is
 * only used to set expectations in the picker label.
 */

export interface OpenRouterModel {
  /** Full provider-qualified id, e.g. ``openrouter:qwen/qwen3-235b-a22b-2507``. */
  id: string;
  /** Short user-facing label, e.g. ``Qwen3 235B``. */
  label: string;
  /** Vendor grouping for the dropdown's optgroup. */
  vendor: string;
  /** One-line context surfacing notable strengths / size / cost class. */
  notes?: string;
  /** True when the model typically streams a separate reasoning trace. */
  thinking?: boolean;
}

export const OPENROUTER_MODELS: readonly OpenRouterModel[] = [
  // Qwen
  {
    id: "openrouter:qwen/qwen3-235b-a22b-2507",
    label: "Qwen3 235B A22B (2507)",
    vendor: "Qwen",
    notes: "Mixture-of-experts, strong reasoning",
  },
  {
    id: "openrouter:qwen/qwq-32b",
    label: "QwQ 32B",
    vendor: "Qwen",
    notes: "Reasoning-tuned",
    thinking: true,
  },

  // Anthropic
  {
    id: "openrouter:anthropic/claude-3.5-sonnet",
    label: "Claude 3.5 Sonnet",
    vendor: "Anthropic",
    notes: "Balanced quality / latency",
  },
  {
    id: "openrouter:anthropic/claude-3.7-sonnet",
    label: "Claude 3.7 Sonnet",
    vendor: "Anthropic",
    notes: "Extended thinking",
    thinking: true,
  },

  // OpenAI
  {
    id: "openrouter:openai/gpt-4o",
    label: "GPT-4o",
    vendor: "OpenAI",
    notes: "Fast, multimodal",
  },
  {
    id: "openrouter:openai/o1",
    label: "o1",
    vendor: "OpenAI",
    notes: "Heavy reasoning",
    thinking: true,
  },

  // Google
  {
    id: "openrouter:google/gemini-2.0-flash-001",
    label: "Gemini 2.0 Flash",
    vendor: "Google",
    notes: "Cheap, fast",
  },
  {
    id: "openrouter:google/gemini-2.5-pro-preview",
    label: "Gemini 2.5 Pro",
    vendor: "Google",
    notes: "Long-context reasoning",
    thinking: true,
  },

  // DeepSeek
  {
    id: "openrouter:deepseek/deepseek-chat",
    label: "DeepSeek Chat",
    vendor: "DeepSeek",
    notes: "General-purpose",
  },
  {
    id: "openrouter:deepseek/deepseek-r1",
    label: "DeepSeek R1",
    vendor: "DeepSeek",
    notes: "Open-weights reasoning",
    thinking: true,
  },

  // Meta
  {
    id: "openrouter:meta-llama/llama-3.3-70b-instruct",
    label: "Llama 3.3 70B Instruct",
    vendor: "Meta",
    notes: "Open weights",
  },

  // Moonshot
  {
    id: "openrouter:moonshotai/kimi-k2",
    label: "Kimi K2",
    vendor: "Moonshot",
    notes: "Trillion-parameter MoE",
  },
  {
    id: "openrouter:moonshotai/kimi-k2-thinking",
    label: "Kimi K2 Thinking",
    vendor: "Moonshot",
    notes: "Reasoning variant",
    thinking: true,
  },

  // Mistral
  {
    id: "openrouter:mistralai/mistral-large-2411",
    label: "Mistral Large (2411)",
    vendor: "Mistral",
  },
];

/**
 * Lookup helper. Returns the catalog entry for ``id`` or ``null`` if the user
 * is running a custom/free-text model.
 */
export function findOpenRouterModel(id: string | null | undefined): OpenRouterModel | null {
  if (!id) return null;
  return OPENROUTER_MODELS.find((m) => m.id === id) ?? null;
}
