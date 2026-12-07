// Typed buffer views through the heap (src/descriptor/metal.rs tests):
// thread i reads element i of an RGBA8 unorm typed SRV (heap slot ud.x) and stores it as
// four floats in a raw UAV (ud.z), and writes 3i + 1 to element i of an R32 uint typed
// UAV (ud.y).
cbuffer U : register(b0) { uint4 ud; };
[numthreads(16, 1, 1)]
void main(uint i : SV_DispatchThreadID)
{
    Buffer<float4> typed = ResourceDescriptorHeap[ud.x];
    RWBuffer<uint> rw = ResourceDescriptorHeap[ud.y];
    RWByteAddressBuffer out_buf = ResourceDescriptorHeap[ud.z];
    out_buf.Store4(i * 16, asuint(typed[i]));
    rw[i] = i * 3 + 1;
}
