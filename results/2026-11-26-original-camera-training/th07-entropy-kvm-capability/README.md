# Entropy sandboxed KVM capability

Entropy reports 12 logical CPUs, approximately 5.2 GiB of available RAM at the initial capability check, and 75 GiB of space available in the experiment directory. Its Linux user can access `/dev/kvm`. The host already passed original whole-credit policy rollout. [Original Momentum and Entropy comparison](../th07-movement-only-four-host)

An isolated 267,323,734-byte QEMU container reported `present=true` and `enabled=true` over QMP. A separate writable sparse 64 MiB qcow2 stored an internal snapshot of a blank 256 MiB VM and loaded it successfully. The tests use a network-disabled, capability-dropped, non-root container and an owned experiment directory. Both test containers terminated after QMP quit. The receipts cover virtualization and storage capability. An original-game guest, first action timings, and physical branch admission remain separate milestones.

[Empty KVM probe](empty-kvm-check.json) · [Blank snapshot save and load](blank-owned-snapshot.json) · [Isolated image definition](Dockerfile)
