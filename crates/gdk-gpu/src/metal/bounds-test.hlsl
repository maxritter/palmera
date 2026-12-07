// Accesses past a buffer view's end (src/descriptor/metal.rs tests): D3D12 gives 0 for such
// reads and drops such writes. Thread i reads raw SRV ud.x at byte ud.w + 4i and typed SRV
// ud.y at element ud.w / 4 + i, stores both in raw UAV ud.z at 8i, and stores to the raw UAV
// at byte ud.w + 4i (past its end as well).
cbuffer U : register(b0) { uint4 ud; };
[numthreads(16, 1, 1)]
void main(uint i : SV_DispatchThreadID)
{
    ByteAddressBuffer raw = ResourceDescriptorHeap[ud.x];
    Buffer<uint> typed = ResourceDescriptorHeap[ud.y];
    RWByteAddressBuffer out_buf = ResourceDescriptorHeap[ud.z];
    out_buf.Store2(i * 8, uint2(raw.Load(ud.w + i * 4), typed[ud.w / 4 + i]));
    out_buf.Store(ud.w + i * 4, 0xdeadbeef);
}
