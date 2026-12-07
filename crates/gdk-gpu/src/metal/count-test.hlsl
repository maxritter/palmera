// Indirect dispatches (src/metal/tests.rs): the first lane of every group
// adds one to the counter, so the counter is the groups that ran. Built with
// no root signature: the test gives it ours (the counter a root UAV).
RWByteAddressBuffer counter : register(u0, space0);

[numthreads(64, 1, 1)]
void main(uint i : SV_GroupIndex)
{
    if (i == 0) {
        uint old;
        counter.InterlockedAdd(0, 1, old);
    }
}
