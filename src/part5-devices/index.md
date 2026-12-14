# Part 5 · Devices — the machine, before the API

> - **Compute tier**: nothing to run. This page is the vocabulary the next six chapters assume, and its one job is to be true of every NVIDIA GPU rather than of this one.
> - **Status**: written - every hardware statement here is a published property of the architecture. The only numbers that are this book's own are the two Chapter 22 measured, and they are quoted with their source named rather than re-measured here.
> - **Build step**: none - Part 5's build steps begin at S21. What is a prerequisite here cannot be skipped by not doing it: it is the vocabulary.
> - **Rule of this book**: this page owns the device vocabulary - SM, warp, block, grid, wave, sector, partition, crossbar, and the other APIs' names for the same things. What each level costs *on this machine* is Chapter 22's; the kernels are Chapter 24's; the Metal backend's names appear where they are used, in Chapter 21.

## First, the gist

A GPU is three resources and a scheduler: registers, on-chip SRAM, and a DRAM path measured in bytes per second, plus a scheduler that hides latency by switching between warps instead of predicting what comes next. Every layer of its organisation answers one question - **how many independent requests can be in flight when the slow one comes back?** - and every performance argument in the next six chapters is that question answered with a number.

Four nested levels carry the words, and confusing two of them is the most common beginner error, because the names are ordinary English:

| Level | What it is | Who shares it | Its job in one word |
|---|---|---|---|
| thread | one instruction stream, its own registers | nothing | the unit you write |
| warp | 32 threads that execute one instruction together | its 32 lanes | the unit the machine schedules |
| block | 1 to 1024 threads, on one SM, that may share memory and synchronise | the block's warps | the unit the machine places |
| grid | every block of one launch | nothing - blocks never meet | the unit you launch |

Beside those four stands the **SM** (streaming multiprocessor): the processor that runs the blocks. A device has tens of them - 48 on the machine this book measures - and each one is a small machine of its own, which is the level most tutorials skip and the level that explains why a kernel with too few warps is slow for reasons no counter will call "occupancy".

## What you'll be able to do

- Place a kernel in the machine: which level runs it, which resource bounds it, and which limit you would hit first by making it wider.
- Do the arithmetic that says why a GPU needs thousands of threads, with your own card's bandwidth and DRAM latency as the inputs.
- Say what memory *moves* - sectors and partitions, not the bytes a lane asked for - and give a stride for which a coalesced request still wastes half its traffic.
- Read the same four concepts in CUDA, AMD's, Metal's and OpenCL's vocabulary, and know which of their words must not be carried into an NVIDIA sentence.

## Lessons

- [ ] 1. Why a GPU is not a fast CPU: latency you cover with company, not with prediction
- [ ] 2. Inside an SM: the four resources that bound any kernel
- [ ] 3. The execution hierarchy: what is scheduled, what is switched, and what is never synchronised
- [ ] 4. The memory organisation: from the byte a lane asked for to the channel that serves it
- [ ] 5. Four vocabularies for one machine: CUDA, AMD, Metal, OpenCL

### Lesson 1 · Why a GPU is not a fast CPU: latency you cover with company, not with prediction

<!-- no-code: this lesson is the machine model, not the engine's code; the engine enters in Chapter 22, whose kernels this vocabulary exists to explain -->

A CPU and a GPU spend their transistors on opposite problems. A CPU takes one thread and makes it finish sooner: wide out-of-order execution, branch prediction, enormous caches, so that a dependent chain of instructions issues at several per cycle. A GPU takes one instruction and makes it cheap: lanes are narrow and in order, caches are small, and there is no prediction at all. What it buys with the transistors instead is **company** - so many independent threads that when one stalls on memory, another is ready to issue.

That is the whole design, and it has a name worth knowing because half the confusing advice online is about it. **SIMT**, single instruction, multiple threads: one instruction is issued for a warp of 32 threads, which execute it in lockstep over their own registers. A branch that splits a warp makes the machine execute both paths and mask the lanes that did not take one - divergence, which Chapter 22 measures rather than repeats folklore about. SIMD is the same idea across vector registers inside *one* thread: same instruction, different lanes of a register, no independent control flow. A CPU's AVX2 and a GPU's warp look alike in a diagram and behave differently the moment a lane wants its own branch.

Now the arithmetic, because this is the part that turns an impression into a requirement. To keep a memory path busy, you need bytes in flight, and the amount is:

<div class="math-display">
$$
\text{bytes in flight} \approx \text{bandwidth} \times \text{latency}
$$
</div>

That is Little's law applied to one channel, and it is why latency is not a performance number you can fix by buying faster clocks. Fill it with this book's own measurements: 247 GB/s of streaming bandwidth (Chapter 22, measured) and a DRAM latency of roughly 500 to 800 cycles (Chapter 22's hierarchy table) at the reported 2,418 MHz. The product is

<div class="math-display">
$$
247 \times 10^{9}\ \text{byte/s} \times \left(207 \text{ to } 331\right)\ \text{ns} \approx 51 \text{ to } 82\ \text{KB in flight}
$$
</div>

*Arithmetic on stated assumptions: the latency range and the clock are Chapter 22's figures for this one device, and the multiplication is the whole claim.*

Fifty-odd kilobytes, and a single thread with one outstanding load has four bytes. Fifteen thousand loads in flight, or about four hundred warp-wide 128-byte loads, spread over 48 multiprocessors. **That is the reason a GPU needs thousands of threads**, and it is a reason you can state with numbers instead of adjectives. It is also why the rest of this Part measures bandwidth rather than FLOPS: on a machine built this way, the scarce resource at decode widths is bytes.

### Lesson 2 · Inside an SM: the four resources that bound any kernel

<!-- no-code: the SM's internals are architecture, not this engine; Chapter 24 shows the same structure through the kernels that use it -->

An SM is not one processor. On the architectures this book runs on it holds four **processing blocks**, and each has its own warp scheduler and dispatch unit - so an SM can issue several warps' instructions per cycle, one per block, and never more. This single fact answers a question that otherwise looks like magic: a kernel with fewer warps resident than the SM has processing blocks leaves issue slots idle no matter how many threads you asked for, and a block of 128 threads (four warps) is the smallest launch that can occupy all four.

Four resources inside the SM decide what a kernel can be:

- **The register file.** A pool of about 64K 32-bit registers per SM, shared by every resident thread. It is the hard limit on residency: `warps resident` is at most the register file divided by `warps per block x 32 lanes x registers per thread`, and a kernel that spends 64 registers per thread halves the warps it can keep compared with one that spends 32. This is why `__launch_bounds__` in Chapter 22 is written *before* the code: it is a promise that lets the compiler spend registers instead of spilling.
- **L1 and shared memory, as one SRAM.** The SM has a single on-chip array, split between an automatic cache and programmer-managed scratch memory; you choose the split, which is why shared memory is the level you program and L1 is the level you get. Bank structure is Chapter 22's subject, and it is a property of this array, not of DRAM.
- **The tensor cores.** Per-processing-block units that multiply small matrices in one instruction - 16 by 16 by 16 on the f16 path in Chapter 24. They are not faster versions of the ordinary lanes; they change the arithmetic intensity at which a kernel is bound by compute at all, which is why the matmul ladder in Chapter 24 has a rung that only becomes reachable once they exist.
- **The issue width behind all of it.** Instructions per cycle, not threads, is what the SM spends; occupancy is how the scheduler keeps that issue width fed while some warps wait.

<figure class="book-figure">{{#include ../figures/5-sm-anatomy.svg}}</figure>

*Figure 5.1 - one SM: four partitions with a warp scheduler each, above one register file and one L1/shared array - the two shared arrays that cap how much work can be resident at all.*

Put the two halves together and you get the number that decides every kernel's shape - the **ridge point**, where the machine's arithmetic and its bandwidth run out at the same moment:

<div class="math-display">
$$
\text{ridge} = \frac{\text{peak FLOP per second}}{\text{peak bytes per second}}
$$
</div>

Chapter 1 already computed the other side of the comparison: a decode step at four and a half bits per weight performs about 3.6 FLOP per byte. Fill the denominator with the measured 247 GB/s and the numerator from your card's spec sheet, and you have the answer to "is this workload memory-bound on *this* machine" without running anything. For a device claiming a few hundred TFLOP/s the ridge lands in the hundreds of FLOP per byte - two orders above 3.6, which is why every decode kernel in Part 5 is a bandwidth problem. The Project below asks you to finish that division for your own card.

### Lesson 3 · The execution hierarchy: what is scheduled, what is switched, and what is never synchronised

<!-- no-code: the same reason as Lesson 1 - this is the machine's contract; Chapters 22 to 25 test it, kernel by kernel -->

The four levels are not four names for one thing; each is handled by different hardware, and the three verbs are what a beginner needs:

- **Blocks are placed.** A block runs entirely on one SM, from its first instruction to its last; it is never migrated. The device's block scheduler hands blocks to SMs as they free up, in an order nobody promises. That is why a kernel must not depend on which block ran first, and why the grid size you compute is a *request* - `ceil(n / threads)` - not a schedule.
- **Warps are switched.** When a warp stalls on a load, the SM's scheduler issues from another resident warp the next cycle. The switch costs nothing worth counting because the stalled warp's registers are already there, and this is the entire mechanism behind "latency hiding". Occupancy is the name for having enough warps to switch to.
- **Nothing in a grid is synchronised.** `__syncthreads()` is a barrier across one block. There is no built-in barrier across blocks: a kernel boundary is the portable one, and a grid-wide barrier needs a cooperative launch. Every reduction, every counter and every "one block writes, another reads" design has to be built around this, which is where atomic operations enter.

<figure class="book-figure">{{#include ../figures/5-execution-hierarchy.svg}}</figure>

*Figure 5.2 - the four levels nested, and the three verbs that are not interchangeable: placement, switching, and the absence of a grid-wide barrier.*

Then the arithmetic that makes the hierarchy visible even before you profile. If the device runs some number of blocks at once - 48 SMs times the blocks each can hold - then a grid of one more than a whole number of waves costs a second wave for the work of one block, and the tail is as expensive as the whole last wave in elapsed time. On 48 SMs, a grid of 49 blocks of one-wave size takes two full waves; a grid of 48 does not. Chapter 22's arithmetic turns that into `blocks x threads_per_block` and reads it off the launch sheet, and it is the first thing to check when a kernel is slower than its byte count says it should be.

Two rules follow, and the rest of Part 5 assumes them:

1. **Never assume an order across blocks.** Design the reduction, the accumulator or the atomic so that any order works, then the hardware's freedom is free.
2. **Block size is a latency-hiding budget, not a preference.** Warps per block must be at least the SM's processing-block count to fill issue slots, and small enough that the register file still holds the warps you want resident. Chapter 22 writes the choice down as `__launch_bounds__` and pays for it in registers.

### Lesson 4 · The memory organisation: from the byte a lane asked for to the channel that serves it

<!-- no-code: this lesson is the machine's memory contract. Chapter 22 measures each level's cost and Chapter 24's kernels are what the granularity below actually does to a quantized row -->

The memory hierarchy is the one part of this page that Chapter 22 also owns, so the split is: **this lesson says what exists and who can see it; Chapter 22 says what each level costs on this machine, with a measured cycle figure.** Five levels, from the SM outward:

| Level | Who can see it | What holds it | Lifetime |
|---|---|---|---|
| registers | one thread | a thread's own values | its instructions |
| shared memory | the threads of one block | programmer-managed scratch | the block |
| L1 and read-only caches | one SM | copies of recent global reads | opportunistic |
| L2 | the whole device, in slices | a cache of DRAM, and the coherence point | opportunistic |
| DRAM (HBM) | the whole device | every weight, every KV row | until you free it |

That is the *space*. The part missing from most introductions is the *granularity*, and it is a ladder of its own:

- **Request.** What one warp's instruction asks for: 32 lanes times the width of the load, contiguous when the addresses are. This is the only unit your source code controls.
- **Sector.** 32 bytes. It is what the memory system actually moves, and every request is rounded up to whole sectors. Half a sector used is a whole sector paid for.
- **Line.** 128 bytes: four sectors, and the unit of an L1 or L2 tag. Chapter 22's figure 22.2 draws transactions at this width, which is why its coalesced and strided arms differ by a factor of 32.
- **Slice and partition.** A line's address does not decide which memory chip serves it - the address is hashed across L2 slices and memory partitions so that neighbouring lines spread out. The hash is not a published function, which is why advice about it is empirical, and why a pathological stride can pile traffic onto one partition while every individual request looks perfect.
- **Crossbar.** The switch between the multiprocessors and the slices. It has finite ports per cycle, so bandwidth is a per-slice, per-cycle quantity, not a property of "the memory".

Two relations come out of that ladder and are worth carrying around, because both can be computed before a single kernel runs:

<div class="math-display">
$$
\text{sectors touched} = \left|\{\text{distinct 32-byte spans the request falls in}\}\right|, \qquad \text{waste} = 32 \times \text{sectors touched} - \text{useful bytes}
$$
</div>

Worked twice, both with 32 lanes and four-byte values, so the only variable is the stride:

- Stride 1 (contiguous): the lanes span 128 bytes, every byte used, four sectors, no waste. This is Chapter 22's coalesced arm.
- Stride 2 (every second float): the lanes span 256 bytes but use 128, so eight sectors are touched and half the traffic is thrown away - while every request is still *coalesced*, in the only sense that word has: the lanes' addresses are contiguous **within** their sectors.
- Stride 8 (every eighth float): 32 lanes span 1,024 bytes, one lane per sector, and the useful fraction is one eighth.

<figure class="book-figure">{{#include ../figures/5-memory-ladder.svg}}</figure>

*Figure 5.3 - the same 32-lane request at three strides: sectors touched, and the traffic fetched and thrown away - then the line itself, hashed across partitions behind a crossbar.*

Which is the distinction this page exists to make: **"coalesced" is a claim about requests, "full sectors" is a claim about traffic, and they are not the same claim.** Chapter 22's kernels are contiguous and equal-width, so both are true there and the difference never shows; the moment a stride, a byte-packed block (18 bytes for 32 weights, Chapter 4) or a row whose length is not a multiple of 32 bytes arrives, the second claim is what the bandwidth sees.

The last piece is where a partition shows up in practice: not as a number in your source, but as a measurement on your machine. Nsight Compute's sector counters - `l1tex__t_sectors_pipe_lsu_mem_global_op_ld` and the `lts__t_sectors` family - count sectors rather than requests, so a kernel you believe is coalesced and which reports four times the sectors you expected is the difference between the two claims, in one number. Chapter 22 uses `ncu` for the same reason.

### Lesson 5 · Four vocabularies for one machine: CUDA, AMD, Metal, OpenCL

<!-- no-code: this lesson is a translation table; the Metal names are used in Chapter 21 and the CUDA names everywhere else -->

The machine in this Part exists as four products, and each renamed the same four levels. Nothing here is a different architecture; the differences are real but they live in the numbers, not the nouns:

| Level | CUDA (NVIDIA) | AMD (ROCm) | Metal (Apple) | OpenCL |
|---|---|---|---|---|
| one instruction stream | thread | work-item | thread | work-item |
| lockstep group | warp, 32 lanes | wavefront, 64 on GCN, 32 or 64 on RDNA | simdgroup, 32 lanes | subgroup |
| shared-memory group | block, up to 1024 | work-group, up to 1024 | threadgroup | work-group |
| everything launched | grid | NDRange | grid of threadgroups | NDRange |
| the processor | SM | compute unit | none published | compute unit |
| scratch memory | shared memory | LDS | threadgroup memory | local memory |

Three of those words have no NVIDIA equivalent in common use, and carrying them across is how a beginner gets corrected in a way that teaches nothing:

- **wavefront** is AMD's lockstep group, and its width is not 32 on most AMD parts. Say warp when you mean an NVIDIA warp; the word you use tells your reader which manual you are quoting.
- **work-item** and **NDRange** are OpenCL's, and OpenCL's model does not promise that a work-group runs on one processor the way CUDA promises a block runs on one SM.
- **compute unit** is AMD's and OpenCL's name for what CUDA calls an SM. They are not identical machines, and the number attached to them is not comparable.

Why this book uses NVIDIA's words: minfer's device layer is CUDA, and its first backend was Metal. Chapter 21 introduces Metal's names where they appear - `threadgroup`, `thread_position_in_grid`, `simdgroup` - and every other chapter speaks CUDA. When you read about a GPU elsewhere, translate first, then compare numbers; comparing a warp against a wavefront without checking the width is the most common wrong comparison in this whole area.

## Project

**No build step: a portrait instead.** Write one page about the device you will measure on, and label every number with where it came from - the vendor's spec sheet, or your own measurement:

- the SM count, the warp width, the maximum threads per block;
- the register file and the shared-memory capacity per SM, and the resulting limit on resident warps for a kernel of 32 and of 64 registers per thread;
- the DRAM bandwidth the spec claims, beside the bandwidth you measured with Chapter 22's streaming copy;
- the ridge point from those two numbers, and what it says about a decode step at the intensity Chapter 1 computed.

Then draw the four levels on one page - thread, warp, block, grid - with the sector and the partition placed where they sit, and no words you could not defend.

## Deliverable

- A one-page machine portrait, every figure sourced, the ridge divided out
- One diagram of the hierarchy of execution and one of the granularity ladder, in your own notation
- Three kernels from Parts 2 to 4 named, each with the limit you predict will bind, and why - the same three you would reach for if a kernel came back slower than its byte count

## How you know you passed

- You can place a kernel on the intensity axis and say which side of the ridge it is on, without a profile.
- You can say why 49 blocks on 48 multiprocessors costs two waves, and what you would change instead of the grid size.
- You can give a stride at which every request is coalesced and half the sectors are wasted, and name the counter that would show it.
- You can name the AMD, Metal and OpenCL words for warp and block, and say which of them you must not use in a sentence about an NVIDIA GPU.
- Your machine portrait's bandwidth is measured, not quoted, and the spec-sheet number is beside it with its disagreement stated.

## Reading

- [pmpp] Kirk and Hwu, *Programming Massively Parallel Processors* (4th edition, 2022) - the machine model, the memory hierarchy and the tiling arithmetic this page compresses into fifteen hundred words.
- [cuda-guide] *CUDA C++ Programming Guide*, NVIDIA - no arXiv ID (vendor manual). The authoritative statement of every constant here: warp width, threads per block, the memory model and the sector counters.
- docs: `docs/CUDA-TECH-PRIMER.md` (the campaign's own vocabulary, at reference depth) and `docs/cuda_tutorial/01-gpu-mental-model.md`; the book's audit of that tutorial is [the CUDA docs audit](../appendix/cuda-docs-audit.md).
- Chapters [22](../22-cuda-the-machine/index.md) and [24](../24-cuda-the-kernel-ladder/index.md) for this machine's costs and for what the tensor cores do with them.

## Backfill

- [x] Question 1: What is the machine made of, and which part of it limits my kernel? (SM, warp, block, grid, and the four resources inside an SM) - Lesson 2's list, ending in the ridge point as a division you can do.
- [x] Question 2: Why does a GPU need thousands of threads? (latency hiding, not throughput) - Lesson 1's product: bandwidth times latency is the bytes in flight, and one thread has four of them.
- [x] Question 3: What does memory actually move? (sectors and partitions, not the bytes a lane asked for) - Lesson 4's ladder and its three strides.
- [x] Question 4: Which vocabulary am I reading? (CUDA, AMD, Metal, OpenCL) - Lesson 5's table, and the three words that do not translate.
