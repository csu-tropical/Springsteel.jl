# Test-only reference implementations: the Springsteel v1.3.0 tile transforms, kept
# verbatim except that every spline inverse transform at the mish is written out as
# the arbitrary-points call it delegated to in v1.3.0
#
#     SItransform!(s)      == SItransform(s.params, s.a, s.mishPoints, s.uMish, 0)
#     SIxtransform(s, u)   == SItransform(s.params, s.a, s.mishPoints, u, 1)
#     SIxxtransform(s, u)  == SItransform(s.params, s.a, s.mishPoints, u, 2)
#
# so that these functions evaluate `basis()` point by point exactly as v1.3.0 did,
# whatever the package's mish-point fast path does. Serial, with locally allocated
# scratch. Used by tile_transform_equivalence.jl to require bitwise equality.

const _RCB = Springsteel.CubicBSpline

_ref_SI!(s, u, d)  = _RCB.SItransform(s.params, s.a, s.mishPoints, u, d)
_ref_SI0!(s)       = _RCB.SItransform(s.params, s.a, s.mishPoints, s.uMish, 0)

function ref_tileTransform_v130!(tile::Springsteel._2DCartesianRiRk,
                                 physical::Array{Float64}, spectral::Array{Float64})
    iDim   = tile.params.iDim
    kDim   = tile.params.kDim
    b_iDim = tile.params.b_iDim
    b_kDim = tile.params.b_kDim
    nvars  = length(tile.params.vars)
    splineBuffer   = zeros(Float64, iDim, b_kDim)
    spline_scratch = zeros(Float64, iDim)

    for v in 1:nvars
        for dr in 0:2
            for z in 1:b_kDim
                r1 = (z - 1) * b_iDim + 1
                isp = tile.ibasis.data[z, v]
                copyto!(isp.a, view(spectral, r1:r1+b_iDim-1, v))
                if dr == 0
                    _ref_SI0!(isp)
                    for r in 1:iDim
                        splineBuffer[r, z] = isp.uMish[r]
                    end
                else
                    _ref_SI!(isp, spline_scratch, dr)
                    for r in 1:iDim
                        splineBuffer[r, z] = spline_scratch[r]
                    end
                end
            end

            kcol = tile.kbasis.data[v]
            wall_du = tile.kbasis.wall_du
            xL = haskey(kcol.params.BCL, "X1") && !isempty(wall_du)
            xR = haskey(kcol.params.BCR, "X1") && !isempty(wall_du)
            for r in 1:iDim
                for z in 1:b_kDim
                    kcol.b[z] = splineBuffer[r, z]
                end
                xL && _RCB.set_ahat_neumann!(kcol, wall_du[r, v, 1, dr+1], :left)
                xR && _RCB.set_ahat_neumann!(kcol, wall_du[r, v, 2, dr+1], :right)
                dr == 0 ? _RCB.SAtransform_bounded!(kcol) : _RCB.SAtransform!(kcol)
                _ref_SI0!(kcol)
                z1 = (r - 1) * kDim + 1
                z2 = z1 + kDim - 1
                if dr == 0
                    copyto!(view(physical, z1:z2, v, 1), kcol.uMish)
                    _ref_SI!(kcol, kcol.uMish, 1)
                    copyto!(view(physical, z1:z2, v, 4), kcol.uMish)
                    _ref_SI!(kcol, kcol.uMish, 2)
                    copyto!(view(physical, z1:z2, v, 5), kcol.uMish)
                elseif dr == 1
                    copyto!(view(physical, z1:z2, v, 2), kcol.uMish)
                else
                    copyto!(view(physical, z1:z2, v, 3), kcol.uMish)
                end
            end
        end
    end
    return physical
end

function ref_tileTransform_v130!(tile::Springsteel._3DCartesianRRR,
                                 physical::Array{Float64}, spectral::Array{Float64})
    iDim   = tile.params.iDim
    jDim   = tile.params.jDim
    kDim   = tile.params.kDim
    b_iDim = tile.params.b_iDim
    b_jDim = tile.params.b_jDim
    b_kDim = tile.params.b_kDim
    splineBuffer_r     = zeros(Float64, iDim, b_jDim, b_kDim)
    splineBuffer_l     = zeros(Float64, jDim, b_kDim)
    splineBuffer_l_1st = zeros(Float64, jDim, b_kDim)
    splineBuffer_l_2nd = zeros(Float64, jDim, b_kDim)
    scratch_i          = zeros(Float64, iDim)
    scratch_j          = zeros(Float64, jDim)

    for v in 1:length(tile.params.vars)
        for dr in 0:2
            for z in 1:b_kDim
                for l in 1:b_jDim
                    idx = (z-1)*b_jDim*b_iDim + (l-1)*b_iDim + 1
                    isp = tile.ibasis.data[l, z, v]
                    copyto!(isp.a, view(spectral, idx:idx+b_iDim-1, v))
                    if dr == 0
                        _ref_SI0!(isp)
                        for r in 1:iDim
                            splineBuffer_r[r, l, z] = isp.uMish[r]
                        end
                    else
                        _ref_SI!(isp, scratch_i, dr)
                        for r in 1:iDim
                            splineBuffer_r[r, l, z] = scratch_i[r]
                        end
                    end
                end
            end

            for r in 1:iDim
                for z in 1:b_kDim
                    jsp = tile.jbasis.data[r, z, v]
                    for l in 1:b_jDim
                        jsp.b[l] = splineBuffer_r[r, l, z]
                    end
                    _RCB.SAtransform!(jsp)
                    _ref_SI0!(jsp)
                    for l in 1:jDim
                        splineBuffer_l[l, z] = jsp.uMish[l]
                    end
                    if dr == 0
                        _ref_SI!(jsp, scratch_j, 1)
                        for l in 1:jDim
                            splineBuffer_l_1st[l, z] = scratch_j[l]
                        end
                        _ref_SI!(jsp, scratch_j, 2)
                        for l in 1:jDim
                            splineBuffer_l_2nd[l, z] = scratch_j[l]
                        end
                    end
                end

                for l in 1:jDim
                    ksp = tile.kbasis.data[r, l, v]
                    for zb in 1:b_kDim
                        ksp.b[zb] = splineBuffer_l[l, zb]
                    end
                    _RCB.SAtransform!(ksp)
                    _ref_SI0!(ksp)

                    i_flat = (r-1)*jDim*kDim + (l-1)*kDim + 1
                    i_flat_end = i_flat + kDim - 1
                    if dr == 0
                        copyto!(view(physical, i_flat:i_flat_end, v, 1), ksp.uMish)
                        _ref_SI!(ksp, ksp.uMish, 1)
                        copyto!(view(physical, i_flat:i_flat_end, v, 6), ksp.uMish)
                        _ref_SI!(ksp, ksp.uMish, 2)
                        copyto!(view(physical, i_flat:i_flat_end, v, 7), ksp.uMish)

                        for zb in 1:b_kDim
                            ksp.b[zb] = splineBuffer_l_1st[l, zb]
                        end
                        _RCB.SAtransform!(ksp)
                        _ref_SI0!(ksp)
                        copyto!(view(physical, i_flat:i_flat_end, v, 4), ksp.uMish)

                        for zb in 1:b_kDim
                            ksp.b[zb] = splineBuffer_l_2nd[l, zb]
                        end
                        _RCB.SAtransform!(ksp)
                        _ref_SI0!(ksp)
                        copyto!(view(physical, i_flat:i_flat_end, v, 5), ksp.uMish)
                    elseif dr == 1
                        copyto!(view(physical, i_flat:i_flat_end, v, 2), ksp.uMish)
                    else
                        copyto!(view(physical, i_flat:i_flat_end, v, 3), ksp.uMish)
                    end
                end
            end
        end
    end
    return physical
end
