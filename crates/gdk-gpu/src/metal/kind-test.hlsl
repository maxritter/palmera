// Typed views read and written in another kind than their format (src/descriptor/metal.rs
// tests), as the title's shaders do: thread i reads element i of an R16G16B16A16_UINT view
// (heap slot ud.x) as half floats, doubles them, stores them through another such view
// (ud.y), then 1 to raw UAV ud.z at 4i.
cbuffer U : register(b0) { uint4 ud; };
[numthreads(16, 1, 1)]
void main(uint i : SV_DispatchThreadID)
{
    RWBuffer<float4> a = ResourceDescriptorHeap[ud.x];
    RWBuffer<float4> b = ResourceDescriptorHeap[ud.y];
    RWByteAddressBuffer done = ResourceDescriptorHeap[ud.z];
    b[i] = (min16float4)a[i] * (min16float)2.0;
    done.Store(i * 4, 1);
}
