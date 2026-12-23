import gt4py.next as gtx

EX = gtx.Dimension("EX")
EY = gtx.Dimension("EY")
# Dimensions are stored in the order of their names: EZ must sort before FacePoint, Mode, QuadPoint.
EZ = gtx.Dimension("EZ")
Mode = gtx.Dimension("Mode")
QuadPoint = gtx.Dimension("QuadPoint")
FacePoint = gtx.Dimension("FacePoint")

Q2MDim = gtx.Dimension("Q2M", kind=gtx.DimensionKind.LOCAL)
F2MDim = gtx.Dimension("F2M", kind=gtx.DimensionKind.LOCAL)
M2QDim = gtx.Dimension("M2Q", kind=gtx.DimensionKind.LOCAL)
M2FDim = gtx.Dimension("M2F", kind=gtx.DimensionKind.LOCAL)
M2MDim = gtx.Dimension("M2M", kind=gtx.DimensionKind.LOCAL)

Q2M = gtx.FieldOffset("Q2M", source=Mode, target=(QuadPoint, Q2MDim))
F2M = gtx.FieldOffset("F2M", source=Mode, target=(FacePoint, F2MDim))
M2Q = gtx.FieldOffset("M2Q", source=QuadPoint, target=(Mode, M2QDim))
M2F = gtx.FieldOffset("M2F", source=FacePoint, target=(Mode, M2FDim))
M2M = gtx.FieldOffset("M2M", source=Mode, target=(Mode, M2MDim))
