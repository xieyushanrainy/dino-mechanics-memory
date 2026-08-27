# Rigid interaction contact pilot v1

This is a representation-only pilot against the deployed seed-42 V3 linear
rigid contact layer. Both candidates consume the same frozen global physical
trunk, preserve its rotation, apply the same deterministic non-penetration
projection, train on rigid objects with the same linear contact/rest objective,
and are evaluated on the same validation episodes.

The experimental candidate replaces V3's strongest-point/plane pooling with a
copy of the deployed soft V4 pointwise interaction trunk. Learned local contact
weights pool the pointwise latent before a recurrent COM-velocity corrector.

The default local pilot uses 32 training UIDs with one rollout per environment
and all 13 rigid validation UIDs with two rollouts per environment. It does not
load sealed test. Results are provisional until repeated with the full training
and validation episode populations and a second seed.
