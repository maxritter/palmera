// Root views read through the heap (src/list/metal.rs; gdk_shader::emit,
// "Root SRVs and root UAVs"): thread i reads the dword at offset ud.y + 4i
// of the raw SRV at heap index ud.x and writes it plus one at offset
// ud.w + 4i of the raw UAV at heap index ud.z. Built with no root
// signature: the test gives it ours.
cbuffer UserData : register(b0, space0) { uint4 ud; };

[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID)
{
    ByteAddressBuffer from = ResourceDescriptorHeap[ud.x];
    RWByteAddressBuffer to = ResourceDescriptorHeap[ud.z];
    to.Store(ud.w + i * 4, from.Load(ud.y + i * 4) + 1);
}
