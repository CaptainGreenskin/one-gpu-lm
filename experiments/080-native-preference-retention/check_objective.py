"""Small CPU check of the retention loss and its gradient before loading 27B weights."""
def check_probabilities():
    import torch
    from objective import bucket_logp
    reference = torch.tensor([[3., 1., -2., 0.], [-1., 0., 5., 2.]], dtype=torch.float64)
    columns = reference.topk(2, dim=-1).indices
    parent = bucket_logp(reference, columns)
    logits = (reference + torch.tensor([[0.1, -0.15, 0.05, 0.1], [0.3, -0.1, 0.05, 0.05]])).requires_grad_()
    def loss(x):
        return (parent.exp() * (parent - bucket_logp(x, columns))).sum(dim=1).mean()
    direct = logits.softmax(-1)
    top = direct.gather(-1, columns)
    expected = torch.cat((top, 1.0-top.sum(-1,keepdim=True)),dim=-1)
    assert torch.allclose(expected, bucket_logp(logits,columns).exp(), atol=1e-12)
    assert abs(float(loss(reference))) < 1e-12 and float(loss(logits).detach()) > 0
    assert torch.autograd.gradcheck(loss,(logits,),eps=1e-6,atol=1e-7)
    extreme = torch.tensor([[400., 3., 1., -400.]], dtype=torch.float32)
    assert torch.isfinite(bucket_logp(extreme, extreme.topk(2).indices)).all()
    check_joint_gradient()


def check_joint_gradient():
    """The split DPO forwards and group-weighted KL must match one joint loss."""
    import torch
    from torch.nn.functional import logsigmoid
    from types import SimpleNamespace
    from objective import forward_kl, reference_buckets
    from one_gpu_lm.training.decision_preference import EncodedDecision, action_log_probability, preference_backward

    class ToyCausal(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table=torch.nn.Parameter(torch.arange(49,dtype=torch.float32).reshape(7,7)/23)

        def forward(self,input_ids,logits_to_keep,**_):
            return SimpleNamespace(logits=self.table[input_ids[:,logits_to_keep]])

    model=ToyCausal()
    pairs=[EncodedDecision((1,2,3,4,0),(1,2,6,0),2,'training'),
           EncodedDecision((3,2,4,1,0),(3,6,2,1,0),1,'training')]
    groups=[[(1,3,6,0),(4,2,5,1,0)],[(3,1,5,0)]]
    def margin(pair):
        def score(ids):
            return action_log_probability(model,ids,pair.prefix_tokens,'cpu')
        return score(pair.chosen)-score(pair.rejected)
    with torch.no_grad():
        base=[float(margin(c)) for c in pairs]
        ref={ids:reference_buckets(model,ids,1,{'anchor_positions':3,'top_k':3},'cpu') for group in groups for ids in group}
        model.table[1,6]+=0.4
        model.table[3,1]-=0.3
    beta,weight=.1,12.
    preference=-sum(logsigmoid(beta*(margin(c)-f)) for c,f in zip(pairs,base))/len(pairs)
    kl=sum(sum(forward_kl(model,ids,ref[ids],'cpu') for ids in group)/len(group) for group in groups)/len(groups)
    direct=torch.autograd.grad(preference+weight*kl,model.table)[0]
    for choice,frozen in zip(pairs,base):
        preference_backward(model,choice,frozen,beta,'cpu',scale=1/len(pairs))
    for group in groups:
        for ids in group:
            (weight*forward_kl(model,ids,ref[ids],'cpu')/(len(groups)*len(group))).backward()
    assert float(direct.abs().sum())>0 and torch.allclose(model.table.grad,direct,rtol=2e-5,atol=2e-7)


if __name__=='__main__':
    check_probabilities()
