# Ember for agents that run all day

Can Ember clearly beat llama.cpp and oMLX at this? This page fixes the test and the rule
first. The results come after it. **In short: no.** The waits are about the same in all
three, and Ember's lead in memory is too small.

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

## Results

M4 MacBook Pro, 16 GB, macOS 27.3, 2026-12-28, with the usual apps open. Ember `f01774a`
with a 16-bit cache, llama.cpp b13741 with Q4_K_M, one slot and no RAM cache for old prompts,
oMLX 0.8.9 on the same weights as Ember, with its cache on the SSD.

| Pass 1 / pass 2 | Longest pause | Pauses over 10 s | All pauses |
| --- | --- | --- | --- |
| **Read ahead** | | | |
| Ember | 68.7 / 71.4 s | 15 / 15 | 445 / 456 s |
| llama.cpp | 64.7 / 64.7 s | 10 / 10 | 411 / 411 s |
| oMLX | 67.4 / 64.9 s | 9 / 8 | 375 / 383 s |
| **As today** | | | |
| Ember | 79.2 / 81.0 s | 24 / 25 | 936 / 945 s |
| llama.cpp | 76.9 / 77.2 s | 23 / 23 | 876 / 876 s |
| oMLX | 67.0 s / failed | 22 | 719 s |

| All memory, peak in the first 38 turns, reading ahead | |
| --- | --- |
| Ember | 4,891 MB |
| llama.cpp | 6,441 MB |
| oMLX | at least 5,239 MB |

Against the rule:

1. **Missed.** Ember's longest pause is 8% longer than llama.cpp's and 6% longer than oMLX's,
   which is close enough. But it takes 24.1% less memory than llama.cpp and at most 6.6%
   less than oMLX's lower bound, and the rule asks for 25%.
2. **Met.** 4.9 GB.
3. **Not measured.** The test was stopped early to free the Mac, after 22 questions to Ember
   and none to the others. With the answer still in the chat, the model answered 5 of 15
   and called a tool for the other 10. With the answer removed, it called a tool for 6 of 7
   and made one up. Without the other engines we can't tell the model from Ember.

What it means:

- **Reading ahead and removing output early halve the waiting, in every engine.** It is worth
  doing in an agent program, and is no reason to choose Ember.
- **The longest pause is reading that nobody can do ahead**: 16,020 new tokens of tool output
  in turn 38. Only faster reading makes it shorter.
- **The lead in memory over llama.cpp may be a setting.** It keeps up to 32 checkpoints of
  53 MB each, and Ember keeps 6. We didn't try it with fewer.

How sure this is:

- oMLX's memory guard slowed it in every run and refused the first prompt of the one that
  failed, because other apps held the memory. It may be faster on a Mac with more to spare.
- Its memory is the footprint alone, sampled every 2 seconds. It ignores
  `scripts/memory_probe.c`, which measured the other two.
- Ember's second run as today moved to battery partway. The memory runs were on battery too.
- The downloaded weights had no chat template where oMLX looks for one. It needs the
  model's own, or it drops the tools without a word.
- Nothing has been run on a machine with 8 GB.
