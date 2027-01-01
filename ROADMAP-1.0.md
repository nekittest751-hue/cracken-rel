# Cracken 1.0 — release roadmap

## Product goal

Cracken 1.0 should work as a useful everyday assistant and a practical coding helper. It should understand the user's intent, preserve the current conversation, respond naturally, and avoid pretending that unsupported capabilities exist.

## Phase 1 — Conversation Core

- [ ] Keep recent conversation context in a structured format.
- [ ] Resolve short follow-ups such as "yes", "why?", "make it shorter" and "continue".
- [ ] Track the active subject and user constraints within the current chat.
- [ ] Detect when the user changes topic.
- [ ] Add regression tests for multi-turn conversations.

**Done when:** a sequence of at least 20 realistic multi-turn test conversations stays on topic and does not repeatedly ask for already supplied information.

## Phase 2 — Everyday Conversation

- [x] Add an everyday intent category and natural short replies.
- [ ] Expand greetings, reactions, small talk, humor, encouragement and casual discussion.
- [ ] Vary phrasing without random irrelevant emotional filler.
- [ ] Match the user's language and approximate formality.
- [ ] Avoid fake claims about feelings, personal experiences or capabilities.

**Done when:** common daily messages receive context-aware, non-identical replies and follow-up turns remain coherent.

## Phase 3 — Code Skills

- [x] Add 17 language families.
- [x] Add 560 Python instruction cards.
- [x] Add topic, keyword, mode, rule, example and priority fields.
- [x] Connect language detection and instruction retrieval to the coding engine.
- [ ] Expand each language with framework-specific packs.
- [ ] Add test fixtures for language detection and skill retrieval.
- [ ] Add versioning and validation for skill packs.

**Done when:** code requests select the right language and relevant instruction cards, and tests verify the selected examples and rules.

## Phase 4 — Code Engine

- [ ] Detect language, framework, runtime and target environment separately.
- [ ] Build code answers from the user's actual requirements, not only generic advice.
- [ ] Support full files, small snippets, explanations and debugging modes.
- [ ] Preserve existing project structure when editing user projects.
- [ ] Check imports, APIs, syntax assumptions and dependency versions.
- [ ] Never claim code was executed unless it actually was.

**Done when:** a coding benchmark covers generation, explanation, debugging and edits across supported languages.

## Phase 5 — Reasoning and Context

- [ ] Introduce structured task state: goal, constraints, known facts and unknowns.
- [ ] Split complex requests into internal subtasks.
- [ ] Keep the final answer concise when the request is simple.
- [ ] Ask one targeted clarification only when necessary.
- [ ] Separate evidence from assumptions.

**Done when:** complex tasks produce answers that satisfy all explicit constraints without dumping internal scratch work.

## Phase 6 — Secret Agent

- [x] Add a pre-output chunk validation step.
- [ ] Validate the complete answer for relevance, contradictions and unsupported claims.
- [ ] Validate code blocks for balanced delimiters, likely syntax mistakes and missing context.
- [ ] Check that the response follows the requested format.
- [ ] Add a safe repair pass with a strict retry limit.
- [ ] Log validation outcomes without exposing private internal reasoning.

**Done when:** deliberate malformed-response fixtures are caught, repairs are bounded, and valid answers are not needlessly rewritten.

## Phase 7 — Knowledge Engine

- [ ] Normalize the knowledge-base schema.
- [ ] Add metadata: topic, language, source, version and confidence.
- [ ] Improve retrieval beyond raw keyword overlap.
- [ ] Rank snippets by relevance and avoid replacing a good answer with an unrelated match.
- [ ] Add a clear fallback when the knowledge base has no useful match.

**Done when:** retrieval tests demonstrate high precision on a curated query set and no irrelevant KB answer overrides a coding or everyday response.

## Phase 8 — Product and Release Quality

- [ ] Test responsive UI on phone, tablet and desktop sizes.
- [ ] Add message retry, stop generation, copy response and clear/new chat behavior.
- [ ] Add accessible keyboard navigation and readable error states.
- [ ] Add health checks and structured server logs.
- [ ] Add automated tests for server routes, streaming and malformed requests.
- [ ] Verify Render build/start commands from a clean deployment.
- [ ] Document known limitations and release notes.

**Done when:** a clean deployment passes smoke tests and the release checklist has no critical failures.

## Release gate

Cracken 1.0 is ready only when:
1. Everyday chat can sustain coherent multi-turn conversation.
2. Coding requests use relevant Code Skills and produce task-specific output.
3. Secret Agent checks complete responses, not only chunk order.
4. Automated tests pass from a clean checkout.
5. The app runs reliably on Render and on mobile browsers.
6. Documentation accurately describes what the model can and cannot do.

## Important implementation note

The current project is a lightweight JavaScript rules-and-retrieval engine. Code Skills improve its instructions and routing, but they do not turn it into a neural LLM. A genuine open-ended language model requires trained model weights and an inference runtime. The roadmap keeps these engineering tracks separate so the product does not overstate its abilities.
