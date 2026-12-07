// Writes past a view's end (src/descriptor/metal.rs tests): D3D12 drops them. Thread i
// stores to element ud.w + i of a typed UAV (heap slot ud.x) and to texel (ud.w + i, 0, 0)
// of a 3D texture UAV (heap slot ud.y), both past their ends, then 1 to raw UAV ud.z at 4i.
cbuffer U : register(b0) { uint4 ud; };
[numthreads(16, 1, 1)]
void main(uint i : SV_DispatchThreadID)
{
    RWBuffer<uint> typed = ResourceDescriptorHeap[ud.x];
    RWTexture3D<float4> volume = ResourceDescriptorHeap[ud.y];
    RWByteAddressBuffer done = ResourceDescriptorHeap[ud.z];
    typed[ud.w + i] = 0xdeadbeef;
    volume[uint3(ud.w + i, ud.w, ud.w)] = float4(1, 2, 3, 4);
    done.Store(i * 4, 1);
}
