# Ember for agents that run all day

Can Ember clearly beat llama.cpp and oMLX at this? This page fixes the test and the rule
first. The results come after it.

## The test

Qwen3.5-4B in 4 bits on the M4 MacBook Pro. A coding assistant works through ten tasks in
61 turns, 102,105 tokens in all, but its chat may only hold 24,000. When a reply ends over
that limit, old tool output is replaced by a note. The engine then has to read nearly
everything after the first note again. `scripts/agents/make.py` has the details. The words
are scripted, and what the tools return is real.

Every engine gets the same text in two ways:

- **As today.** Output is removed when the chat is over the limit, and the prompt is read
  when it is sent.
- **Read ahead.** Output is also removed early, when the assistant has finished and the user
  has to write. The part of the next prompt that is known already is sent ahead. This is what
  Ember would do by itself. The servers get it as one more ordinary request, because any
  agent program could send that today.

The pause is what is left after the user wrote for 30 seconds, a command ran for 5 or a file
was read in 0.1. Those times are assumed.

Whether tasks still succeed is measured with 24 questions about earlier work. For 7 of them
the answer is in output that was removed, so the right move is to call the tool again.
This is a stand-in for whole tasks and doesn't replace them.

## The rule, set before any result

Ember clearly wins if all of this holds against each engine, both reading ahead:

1. Its longest pause is at most half as long, **or** it is no more than 10% longer and Ember
   takes at least 25% less memory.
2. It stays below 5.5 GB in all, so that an 8 GB machine keeps some for macOS and a browser.
3. It gives at most two fewer good answers. Calling the right tool again counts as good when
   the answer had been removed.

If not, we drop the idea of an engine for all-day agents as the way to get ahead.
