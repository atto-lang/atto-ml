# Optional userland ML package plan (proposed)

Status: design only. The 22 user-created private repositories in github.com/atto-ml are now present. Repository existence is not evidence of package releases, ownership transfers or native framework implementation. Foundational atto-lang repositories remain in place.

## Canonical dependency direction

The userland framework surfaces (PyTorch-inspired eager modules, TensorFlow-inspired variables/graphs and JAX-inspired pure transforms) depend on atto-ml, atto-autograd and atto-tensor. All three use one tensor representation and one derivative engine. Generic mathematical semantics belong to the underlying libraries; frontend conveniences must delegate to them. Conformance is independent evidence and must not become a production dependency.

The machine-readable routing catalog is [userland-routing.v1.json](../integration/userland-routing.v1.json). It is a proposed ownership/dependency graph, not a package-manager lockfile or a capability manifest.

- atto-tensor: layout, dtype, shape/stride validation, owning buffers, borrowed views, CPU math.
- atto-autograd: derivative rules, saved-value ownership, graph/tape lifetime, accumulation.
- atto-ml: canonical layer and optimizer math, training, model execution, device adapters. Existing Linear and autograd integration examples are retained; do not create a parallel optimizer.
- atto-ml/atto-pytorch (existing repository; API proposed): eager Module/Parameter ergonomics, explicit backward, parameter registration and state dictionaries.
- atto-ml/atto-tensorflow (existing repository; API proposed): Variable, GradientTape surface, staged graphs and execution policy.
- atto-ml/atto-jax (existing repository; API proposed): grad/value_and_grad, JVP/VJP, vmap, explicit immutable transform state and specialization.
- atto-ml-conformance: independent numerical oracles, negative controls, formal models and exact-revision execution receipts.
- atto-data-science: optional consumer, not an LLM dependency.

## Migration gates

The OresLLM projects already cover many corresponding roles. Compare exported APIs, ownership/alias rules, license and history, source/test completeness, and open branches before any consolidation. Initially link to those repositories rather than copying files or renaming repositories. Keep both existing histories and existing package consumers intact. A repository transfer, visibility change, release or deletion is out of scope; independently authorize it with an owner/rollback plan.

The canonical Atto libraries have existing numerical and KAN work: atto-ml #10 (affine reference), #14–16 (KAN/VJP), and atto-autograd #9 (workspace evidence). This plan is independent: no replacement of those implementations or acceptance gates. The legacy Oreslang ML repository search found no matching open framework/userland proposal in the inspected results; recheck overlap before implementing or merging.

Use the generic primitives to build a small verified Linear/Parameter workflow before any claim of framework parity. The dedicated NN, optimizer, graph IR, device and accelerator repositories exist under atto-ml; promote semantic ownership from existing foundations only after stable public interfaces, implementation reconciliation and native guest verification. The deferred catalog means implementation ownership deferred, not repository absence. No mandatory dependency on Python, commercial serving, or OresLLM-specific packages; commercial deployment remains separately governed. Atto Mini does not acquire a dependency on this userland stack.

## First implementation acceptance

1. Pin the canonical tensor, autograd and ML commits; verify public API signatures and compiler acceptance using current .atto syntax and ownership markers.
2. Implement a shared Linear forward + reverse pass + SGD step; explicit shape, dtype, ownership, failure and parameter-generation contracts. Reuse existing implementations; no separate math in each facade.
3. Execute the same small deterministic training example through all three facades on actual applicable backends, with independent expected weights and loss, wrong-oracle, malformed shape, stale tape and forbidden mutation controls.
4. Only promote individual capabilities after stepful exact-revision guest evidence. Current scalar learning receipts do not prove general tensors, a framework runtime, GPU execution or a complete training API.
