// Parametric STAR-CCM+ 2602 batch macro for DPanel multi-wing pure-airframe S-A RANS.
//
// Features:
//   - Positive-y hemispherical half-model (y >= 0; y = 0 is Symmetry plane, outer hemisphere is Freestream).
//   - Quad-Dominant Parallel Polyhedral volume mesher (Resurfacer QUAD + EnhancedConformality + PARALLEL mode)
//     with Prism layers sized for y+ ~ 30 wall-function log-law region and hard < 3,000,000 cell cap.
//   - Supports BOTH single-case mode (-Dcase.id, -Dcase.alpha_deg, -Dcase.out_dir) AND
//     multi-AoA warm-start continuation mode (-Dcase.id_list, -Dcase.alpha_list, -Dcase.results_root)
//     so each geometry is meshed ONCE and solved sequentially across its 4 AoAs (4x faster startup/meshing).
//
// Symmetry convention (strict DPanel global rule):
//   - Positive-y half-model (y >= 0).
//   - Full-aircraft loads: CL/CD = 2.0 * F_half / (q_inf * S_ref_full),
//                          CM_y  = 2.0 * M_y_half / (q_inf * S_ref_full * c_ref_full).
//   - Surface CSV exports wet-wall faces ONLY (Airframe_Wall boundary):
//       x, y, z, area, nx, ny, nz, Cp, Cf_x, Cf_y, Cf_z

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.Vector;

import star.base.neo.DoubleVector;
import star.base.neo.NeoObjectVector;
import star.base.report.AreaAverageReport;
import star.base.report.MaxReport;
import star.base.report.ReportMonitor;
import star.base.report.SumReport;
import star.common.Boundary;
import star.common.Continuum;
import star.common.Dimensions;
import star.common.FieldFunction;
import star.common.FreeStreamBoundary;
import star.common.FvRepresentation;
import star.common.GeometryPart;
import star.common.PartSurface;
import star.common.PhysicsContinuum;
import star.common.Region;
import star.common.Simulation;
import star.common.StarMacro;
import star.common.SteadyModel;
import star.common.StepStoppingCriterion;
import star.common.SymmetryBoundary;
import star.common.Units;
import star.common.UserFieldFunction;
import star.common.WallBoundary;
import star.common.XyzInternalTable;
import star.segregatedenergy.SegregatedEnergySolver;
import star.segregatedenergy.SegregatedFluidEnthalpyModel;
import star.segregatedflow.SegregatedFlowModel;
import star.segregatedflow.SegregatedFlowSolver;
import star.dualmesher.DualAutoMesher;
import star.energy.ConstantSpecificHeat;
import star.energy.SpecificHeatProperty;
import star.energy.StaticTemperatureProfile;
import star.energy.SutherlandLaw;
import star.energy.WallThermalOption;
import star.flow.ConvectiveFluxOption;
import star.flow.DynamicViscosityProperty;
import star.flow.FlowUpwindOption;
import star.flow.ForceCoefficientReport;
import star.flow.ForceReportForceOption;
import star.flow.IdealGasModel;
import star.flow.InitialPressureProfile;
import star.flow.MomentCoefficientReport;
import star.flow.ReferencePressure;
import star.material.Material;
import star.material.SingleComponentGasModel;
import star.meshing.AutoMeshOperation;
import star.meshing.BaseSize;
import star.meshing.CadPart;
import star.meshing.IntersectPartsOperation;
import star.meshing.MeshOperationManager;
import star.meshing.MeshOperationPart;
import star.meshing.MeshPartFactory;
import star.meshing.MesherBase;
import star.meshing.MesherParallelModeOption;
import star.meshing.PartImportManager;
import star.meshing.PartsMinimumSurfaceSize;
import star.meshing.PartsMinimumSurfaceSizeOption;
import star.meshing.PartsTargetSurfaceSize;
import star.meshing.PartsTargetSurfaceSizeOption;
import star.meshing.PartsRemesherTetPolyWakeRefinementOption;
import star.meshing.PartsRemesherTetPolyWakeRefinementSet;
import star.meshing.PartsWakeRefinementValuesManager;
import star.meshing.SimpleBlockPart;
import star.meshing.SimpleSpherePart;
import star.meshing.SubtractPartsOperation;
import star.meshing.SurfaceCurvature;
import star.meshing.SurfaceCustomMeshControl;
import star.metrics.ThreeDimensionalModel;
import star.prismmesher.CustomPrismValuesManager;
import star.prismmesher.NumPrismLayers;
import star.prismmesher.PartsCustomPrismsOption;
import star.prismmesher.PartsCustomizePrismMesh;
import star.prismmesher.PrismAutoMesher;
import star.prismmesher.PrismLayerStretching;
import star.prismmesher.PrismStretchingOption;
import star.prismmesher.PrismThickness;
import star.prismmesher.PrismWallThickness;
import star.resurfacer.ResurfacerAutoMesher;
import star.resurfacer.ResurfacerElementTypeOption;
import star.resurfacer.SurfaceGrowthRate;
import star.saturb.SaAllYplusWallTreatment;
import star.saturb.SaTurbCurvatureCorrectionOption;
import star.saturb.SaTurbModel;
import star.saturb.SaTurbSolver;
import star.saturb.SpalartAllmarasTurbulence;
import star.turbulence.RansTurbulenceModel;
import star.turbulence.TurbulentModel;
import star.turbulence.TurbulentViscosityRatioProfile;
import star.vis.CurrentView;
import star.vis.PartDisplayer;
import star.vis.PlaneSection;
import star.vis.Scene;

public class RunSaRansCase extends StarMacro {

    private static final double SYMMETRY_FACTOR = 2.0;

    private static final java.util.Properties CASE_PROPS = new java.util.Properties();

    private static void loadCaseProps() {
        CASE_PROPS.clear();
        String propsPath = System.getenv("DPANEL_CASE_PROPS");
        if (propsPath != null && !propsPath.trim().isEmpty()) {
            File pf = new File(propsPath.trim());
            if (!pf.isFile()) {
                throw new IllegalArgumentException("DPANEL_CASE_PROPS file does not exist: " + pf);
            }
            try (java.io.InputStreamReader r = new java.io.InputStreamReader(
                    new java.io.FileInputStream(pf), java.nio.charset.StandardCharsets.UTF_8)) {
                CASE_PROPS.load(r);
            } catch (IOException e) {
                throw new RuntimeException("Failed reading DPANEL_CASE_PROPS: " + pf, e);
            }
        }
    }

    private static String reqProp(String key) {
        String val = CASE_PROPS.getProperty(key);
        if (val == null || val.trim().isEmpty()) {
            val = System.getProperty(key);
        }
        if (val == null || val.trim().isEmpty()) {
            throw new IllegalArgumentException("Missing required case property: " + key);
        }
        return val.trim();
    }

    private static String optProp(String key, String defVal) {
        String val = CASE_PROPS.getProperty(key);
        if (val == null || val.trim().isEmpty()) {
            val = System.getProperty(key);
        }
        if (val == null || val.trim().isEmpty()) {
            return defVal;
        }
        return val.trim();
    }

    private static double dblProp(String key, double defVal) {
        String val = optProp(key, "");
        if (val.isEmpty()) {
            return defVal;
        }
        return Double.parseDouble(val);
    }

    private static int intProp(String key, int defVal) {
        String val = optProp(key, "");
        if (val.isEmpty()) {
            return defVal;
        }
        return Integer.parseInt(val);
    }

    private static long longProp(String key, long defVal) {
        String val = optProp(key, "");
        if (val.isEmpty()) {
            return defVal;
        }
        return Long.parseLong(val);
    }

    private static boolean boolProp(String key, boolean defVal) {
        String val = optProp(key, "");
        if (val.isEmpty()) {
            return defVal;
        }
        return Boolean.parseBoolean(val);
    }

    @Override
    public void execute() {
        Locale.setDefault(Locale.US);
        loadCaseProps();
        Simulation sim = getActiveSimulation();

        // 1. Parse single-case OR multi-AoA warm-start properties
        final String geomId = reqProp("case.geom_id");
        final String stepPath = reqProp("case.step_path");
        final String idListStr = optProp("case.id_list", "");
        final String alphaListStr = optProp("case.alpha_list", "");
        final String resultsRootStr = optProp("case.results_root", "");

        final String[] caseIds;
        final double[] alphasDeg;
        final File[] outDirs;
        if (!idListStr.isEmpty()) {
            String[] rawIds = idListStr.split(",");
            String[] rawAs = alphaListStr.split(",");
            if (rawIds.length == 0 || rawIds.length != rawAs.length) {
                throw new IllegalArgumentException(
                        "case.id_list and case.alpha_list must have equal non-zero lengths");
            }
            if (resultsRootStr.isEmpty()) {
                throw new IllegalArgumentException("Multi-AoA mode requires -Dcase.results_root");
            }
            caseIds = new String[rawIds.length];
            alphasDeg = new double[rawIds.length];
            outDirs = new File[rawIds.length];
            for (int i = 0; i < rawIds.length; i++) {
                caseIds[i] = rawIds[i].trim();
                alphasDeg[i] = Double.parseDouble(rawAs[i].trim());
                outDirs[i] = new File(resultsRootStr, caseIds[i]);
                if (!outDirs[i].exists() && !outDirs[i].mkdirs()) {
                    throw new RuntimeException("Failed to create output directory: " + outDirs[i]);
                }
            }
        } else {
            String cid = reqProp("case.id");
            File od = new File(reqProp("case.out_dir"));
            if (!od.exists() && !od.mkdirs()) {
                throw new RuntimeException("Failed to create output directory: " + od);
            }
            caseIds = new String[]{cid};
            alphasDeg = new double[]{dblProp("case.alpha_deg", 0.0)};
            outDirs = new File[]{od};
        }

        final double mach = dblProp("case.mach", 0.30);
        final double reynolds = dblProp("case.reynolds", 3.0e6);
        final double pInf = dblProp("case.p_inf", 101325.0);
        final double tInf = dblProp("case.t_inf", 288.15);
        final double rhoInf = dblProp("case.rho_inf", 1.225);
        final double uInf = dblProp("case.u_inf", mach * Math.sqrt(1.4 * 287.058 * tInf));
        final double muInf = dblProp("case.mu_inf", 1.7894e-5);
        final double qInf = dblProp("case.q_inf", 0.5 * rhoInf * uInf * uInf);
        final double sRefFull = dblProp("case.s_ref", 1.0);
        final double cRef = dblProp("case.c_ref", 1.0);
        final double xRef = dblProp("case.x_ref", 0.0);
        final double yRef = dblProp("case.y_ref", 0.0);
        final double zRef = dblProp("case.z_ref", 0.0);
        final double airframeExtent = dblProp("case.airframe_extent", Math.max(4.0 * cRef, 0.5 * Math.sqrt(Math.max(sRefFull, 1e-6))));
        final double targetYplus = dblProp("case.target_yplus", 1.0);
        final double yPlus1Centroid = dblProp("case.y_plus1_centroid", 5.0e-6);
        final double prismFirstLayer = dblProp("case.prism_first_layer", 2.0 * targetYplus * yPlus1Centroid);
        final double farfieldMult = dblProp("case.farfield_mult", 30.0);
        final int maxIters = intProp("case.max_iters", 850);
        final int numPrismLayers = intProp("case.prism_layers", 20);
        final double prismStretch = dblProp("case.prism_stretch", 1.30);
        final double wakeSpreadDeg = dblProp("case.wake_spread_deg", 10.0);
        final long targetVolumeCells = longProp("case.target_cells", 900000L);
        final long maxVolumeCells = longProp("case.max_cells", 3000000L);
        final double l1TolCl = dblProp("case.l1_tol_cl", 1.0e-3);
        final double l1TolCd = dblProp("case.l1_tol_cd", 1.0e-4);
        final double l1TolCmy = dblProp("case.l1_tol_cmy", 5.0e-4);
        final int l1WindowCount = intProp("case.l1_window_count", 4);
        final int avgIters = intProp("case.avg_iters", 50);
        final int chunkIters = intProp("case.chunk_iters", 20);
        final boolean saveSim = boolProp("case.save_sim", false);
        final boolean meshOnly = boolProp("case.mesh_only", false);
        final boolean premeshed = boolProp("case.premeshed", false);
        final boolean saveMeshSim = boolProp("case.save_mesh_sim", true);
        final String meshOutDirStr = optProp("case.mesh_out_dir", outDirs[0].getAbsolutePath());

        Units mUnit = sim.getUnitsManager().getPreferredUnits(
                Dimensions.Builder().length(1).build());
        Units degUnit = sim.getUnitsManager().getPreferredUnits(
                Dimensions.Builder().angle(1).build());

        sim.println(String.format(
                "=== DPanel S-A RANS 2602 Job: geom=%s, n_aoas=%d, M=%.4f, Re=%.3e, y+_tgt=%.1f, max_cells=%d, meshOnly=%s, premeshed=%s ===",
                geomId, caseIds.length, mach, reynolds, targetYplus, maxVolumeCells, meshOnly, premeshed));

        Region region;
        Boundary symBnd;
        Boundary fsBnd;
        Boundary wallBnd;
        long volumeCells;
        double rFar = Math.max(farfieldMult * cRef, 15.0 * airframeExtent);
        double lenScale = Math.max(cRef, 0.35 * Math.sqrt(Math.max(sRefFull, 1e-6)));
        double baseSize = Math.max(0.175 * lenScale, 1.0e-3);
        double totalPrismThick = prismFirstLayer * (Math.pow(prismStretch, numPrismLayers) - 1.0) / (prismStretch - 1.0);

        if (premeshed) {
            region = sim.getRegionManager().getRegion("Fluid");
            symBnd = region.getBoundaryManager().getBoundary("Symmetry");
            fsBnd = region.getBoundaryManager().getBoundary("Freestream");
            wallBnd = region.getBoundaryManager().getBoundary("Airframe_Wall");
            FvRepresentation fvRepPre = (FvRepresentation) sim.getRepresentationManager().getDefaultFvRepresentation();
            volumeCells = fvRepPre.getCellCount();
            sim.println(String.format("Loaded pre-meshed Fluid region: volumeCells=%d", volumeCells));
        } else {
            long tMeshStart = System.nanoTime();

            // 2. Import y >= 0 airframe half-solid STEP & rename surfaces BEFORE booleans
            PartImportManager pim = sim.get(PartImportManager.class);
            pim.importCadPart(stepPath, "SharpEdges", 30.0, 2, true, 1.0E-5, true, false, false, false);

            Collection<GeometryPart> importedParts = new ArrayList<>();
            int partIdx = 0;
            for (GeometryPart p : sim.getGeometryPartManager().getParts()) {
                if (p.getPresentationName().contains(geomId) || p instanceof CadPart) {
                    importedParts.add(p);
                    int sIdx = 0;
                    for (PartSurface ps : p.getPartSurfaces()) {
                        ps.setPresentationName(String.format("AIRFRAME_WALL_%d_%d", partIdx, sIdx++));
                    }
                    partIdx++;
                }
            }
            if (importedParts.isEmpty()) {
                throw new RuntimeException("No CAD parts imported from STEP: " + stepPath);
            }

            // 3. Build positive-y hemispherical farfield (R_far = max(30*cRef, 15*airframeExtent))
            double cx = xRef;
            double cz = zRef;

            MeshPartFactory mpf = sim.get(MeshPartFactory.class);
            SimpleSpherePart ffSphere = mpf.createNewSpherePart(sim.getGeometryPartManager());
            ffSphere.setPresentationName("Farfield_Sphere");
            ffSphere.getOrigin().setCoordinate(mUnit, mUnit, mUnit, new DoubleVector(new double[]{cx, 0.0, cz}));
            ffSphere.getRadius().setValueAndUnits(rFar, mUnit);
            for (PartSurface ps : ffSphere.getPartSurfaces()) {
                ps.setPresentationName("FREESTREAM_HEMISPHERE");
            }

            // Clip sphere strictly to y >= 0 using a large half-space block (only y=0 plane cuts sphere)
            SimpleBlockPart posYBlock = mpf.createNewBlockPart(sim.getGeometryPartManager());
            posYBlock.setPresentationName("PosY_HalfSpace");
            posYBlock.getCorner1().setCoordinate(mUnit, mUnit, mUnit,
                    new DoubleVector(new double[]{cx - 1.5 * rFar, 0.0, cz - 1.5 * rFar}));
            posYBlock.getCorner2().setCoordinate(mUnit, mUnit, mUnit,
                    new DoubleVector(new double[]{cx + 1.5 * rFar, 1.5 * rFar, cz + 1.5 * rFar}));
            for (PartSurface ps : posYBlock.getPartSurfaces()) {
                ps.setPresentationName("SYMMETRY_Y0_PLANE");
            }

            Set<GeometryPart> partsBeforeInt = new HashSet<>(sim.getGeometryPartManager().getParts());
            IntersectPartsOperation intersectOp =
                    (IntersectPartsOperation) sim.get(MeshOperationManager.class)
                            .createIntersectPartsOperation(new NeoObjectVector(new Object[]{ffSphere, posYBlock}));
            intersectOp.setPresentationName("Farfield_HalfDome");
            intersectOp.setPerformCADBoolean(true);
            intersectOp.execute();
            GeometryPart farfieldHalf = findNewPart(sim, partsBeforeInt, "Farfield_Dome_PosY");
            farfieldHalf.setPresentationName("Farfield_Dome_PosY");

            Collection<GeometryPart> subInputs = new ArrayList<>();
            subInputs.add(farfieldHalf);
            subInputs.addAll(importedParts);
            Set<GeometryPart> partsBeforeSub = new HashSet<>(sim.getGeometryPartManager().getParts());
            SubtractPartsOperation subOp =
                    (SubtractPartsOperation) sim.get(MeshOperationManager.class)
                            .createSubtractPartsOperation(new NeoObjectVector(subInputs.toArray()));
            subOp.setPresentationName("Subtract_Airframe");
            subOp.getTargetPartManager().setObjects(farfieldHalf);
            subOp.setPerformCADBoolean(true);
            subOp.execute();

            MeshOperationPart fluidPart = (MeshOperationPart) findNewPart(sim, partsBeforeSub, "Fluid_Domain_PosY");
            fluidPart.setPresentationName("Fluid_Domain_PosY");

            // 4. Create Region using non-deprecated 5-arg overload (OneRegionPerPart ignores any pre-created empty Region)
            sim.getRegionManager().newRegionsFromParts(
                    new NeoObjectVector(new Object[]{fluidPart}),
                    "OneRegionPerPart",
                    "OneBoundaryPerPartSurface",
                    "OneFeatureCurve",
                    true);
            Collection<Region> createdRegs = sim.getRegionManager().getRegions();
            if (createdRegs.isEmpty()) {
                throw new RuntimeException("newRegionsFromParts created no Region!");
            }
            region = createdRegs.iterator().next();
            region.setPresentationName("Fluid");

            symBnd = region.getBoundaryManager().createEmptyBoundary();
            symBnd.setPresentationName("Symmetry");
            symBnd.setBoundaryType(SymmetryBoundary.class);

            fsBnd = region.getBoundaryManager().createEmptyBoundary();
            fsBnd.setPresentationName("Freestream");
            fsBnd.setBoundaryType(FreeStreamBoundary.class);

            wallBnd = region.getBoundaryManager().createEmptyBoundary();
            wallBnd.setPresentationName("Airframe_Wall");
            wallBnd.setBoundaryType(WallBoundary.class);

            // Reusable geometric classification field functions (fallback only if Parasolid strips all tags)
            UserFieldFunction clsAbsNyFF = getOrCreateFF(sim, "_Cls_Abs_Ny", "abs($$Area[1]) / max(mag($$Area), 1e-30)");
            UserFieldFunction clsAbsYFF = getOrCreateFF(sim, "_Cls_Abs_Y", "abs($${Position}[1])");
            UserFieldFunction clsRadFF = getOrCreateFF(
                    sim, "_Cls_Rad",
                    String.format(Locale.US, "sqrt(pow($${Position}[0]-(%.12e),2) + pow($${Position}[1],2) + pow($${Position}[2]-(%.12e),2))", cx, cz));
            UserFieldFunction clsAreaFF = getOrCreateFF(sim, "_Cls_Area", "mag($$Area)");
            star.common.Representation clsRep = pickClassificationRep(sim);

            List<Boundary> existingBnds = new ArrayList<>(region.getBoundaryManager().getBoundaries());
            sim.println(String.format("Region '%s' created with %d initial boundaries (clsRep=%s)",
                    region.getPresentationName(), existingBnds.size(), clsRep != null ? clsRep.getPresentationName() : "null"));
            for (Boundary b : existingBnds) {
                String bn = b.getPresentationName();
                if (bn.equals("Symmetry") || bn.equals("Freestream") || bn.equals("Airframe_Wall")) {
                    continue;
                }
                Collection<PartSurface> pSurfs = b.getPartSurfaceGroup().getObjects();
                for (PartSurface ps : new ArrayList<>(pSurfs)) {
                    String psName = ps.getPresentationName();
                    String qualName = ps.getQualifiedName();
                    String tagLow = (bn + " " + psName + " " + qualName).toLowerCase(Locale.ROOT);

                    String route;
                    if (tagLow.contains("symmetry_y0_plane") || tagLow.contains("posy_halfspace")) {
                        symBnd.getPartSurfaceGroup().addObjects(ps);
                        route = "Symmetry";
                    } else if (tagLow.contains("freestream_hemisphere") || tagLow.contains("farfield_sphere")) {
                        fsBnd.getPartSurfaceGroup().addObjects(ps);
                        route = "Freestream";
                    } else if (tagLow.contains("airframe_wall")) {
                        wallBnd.getPartSurfaceGroup().addObjects(ps);
                        route = "Airframe_Wall";
                    } else {
                        double bArea = evalSumReport(sim, b, clsAreaFF, "_Tmp_A_" + bn, clsRep);
                        double bMeanAbsNy = evalAreaAvgReport(sim, b, clsAbsNyFF, "_Tmp_Ny_" + bn, clsRep);
                        double bMaxAbsY = evalMaxReport(sim, b, clsAbsYFF, "_Tmp_MaxY_" + bn, clsRep);
                        double bMaxR = evalMaxReport(sim, b, clsRadFF, "_Tmp_MaxR_" + bn, clsRep);
                        if (bMeanAbsNy > 0.995 && bMaxAbsY <= 0.01 * rFar && bArea >= 0.25 * Math.PI * rFar * rFar) {
                            symBnd.getPartSurfaceGroup().addObjects(ps);
                            route = "Symmetry(geom)";
                        } else if (bMaxR >= 0.92 * rFar && bArea >= 1.2 * Math.PI * rFar * rFar) {
                            fsBnd.getPartSurfaceGroup().addObjects(ps);
                            route = "Freestream(geom)";
                        } else {
                            wallBnd.getPartSurfaceGroup().addObjects(ps);
                            route = "Airframe_Wall(geom)";
                        }
                        sim.println(String.format(
                                "    geom metrics: area=%.3f, mean|ny|=%.5f, max|y|=%.4f, maxR=%.3f, rFar=%.3f",
                                bArea, bMeanAbsNy, bMaxAbsY, bMaxR, rFar));
                    }
                    sim.println(String.format(
                            "  Surface route: bnd='%s' ps='%s' qual='%s' -> %s",
                            bn, psName, qualName, route));
                }
                if (b.getPartSurfaceGroup().getObjects().isEmpty()) {
                    Vector<Boundary> toRemove = new Vector<>();
                    toRemove.add(b);
                    region.getBoundaryManager().removeBoundaries(toRemove);
                }
            }
            if (symBnd.getPartSurfaceGroup().getObjects().isEmpty()) {
                throw new RuntimeException("No PartSurfaces routed to Symmetry (y=0) boundary!");
            }
            if (fsBnd.getPartSurfaceGroup().getObjects().isEmpty()) {
                throw new RuntimeException("No PartSurfaces routed to Freestream hemisphere boundary!");
            }
            if (wallBnd.getPartSurfaceGroup().getObjects().isEmpty()) {
                throw new RuntimeException("No PartSurfaces routed to Airframe_Wall boundary!");
            }

            // 5. Automated Mesh: Quad-Dominant Resurfacer + Parallel Mode + Polyhedral + y+~1 WALL_THICKNESS Prism Layers
            AutoMeshOperation autoMesh = sim.get(MeshOperationManager.class).createAutoMeshOperation(
                    Arrays.asList(
                            "star.resurfacer.ResurfacerAutoMesher",
                            "star.dualmesher.DualAutoMesher",
                            "star.prismmesher.PrismAutoMesher"
                    ),
                    new NeoObjectVector(new Object[]{fluidPart}));
            autoMesh.setPresentationName("Auto_Poly_QuadDom_Parallel_y1");
            autoMesh.getMesherParallelModeOption().setSelected(MesherParallelModeOption.Type.PARALLEL);

            for (MesherBase mb : autoMesh.getMeshersCollection()) {
                if (mb instanceof ResurfacerAutoMesher) {
                    ResurfacerAutoMesher rm = (ResurfacerAutoMesher) mb;
                    rm.getResurfacerElementTypeOption().setSelected(ResurfacerElementTypeOption.Type.QUAD);
                    rm.setDoCurvatureRefinement(true);
                    rm.setDoProximityRefinement(true);
                    rm.setDoAlignedMeshing(true);
                } else if (mb instanceof DualAutoMesher) {
                    DualAutoMesher dm = (DualAutoMesher) mb;
                    dm.setEnhancedConformality(true);
                } else if (mb instanceof PrismAutoMesher) {
                    PrismAutoMesher pm = (PrismAutoMesher) mb;
                    pm.getPrismStretchingOption().setSelected(PrismStretchingOption.Type.WALL_THICKNESS);
                }
            }

            autoMesh.getDefaultValues().get(BaseSize.class).setValue(baseSize);

            double curvPts = 24.0;
            SurfaceCurvature surfCurv = autoMesh.getDefaultValues().get(SurfaceCurvature.class);
            surfCurv.setNumPointsAroundCircle(curvPts);

            SurfaceGrowthRate surfGrowth = autoMesh.getDefaultValues().get(SurfaceGrowthRate.class);
            surfGrowth.setGrowthRateOption(SurfaceGrowthRate.GrowthRateOption.USER_SPECIFIED);
            surfGrowth.setGrowthRate(1.30);

            autoMesh.getDefaultValues().get(NumPrismLayers.class).getNumLayersValue().getQuantity().setValue(numPrismLayers);
            autoMesh.getDefaultValues().get(PrismWallThickness.class).setValueAndUnits(prismFirstLayer, mUnit);
            PrismLayerStretching maybeStretch = autoMesh.getDefaultValues().has(PrismLayerStretching.class);
            if (maybeStretch != null) {
                maybeStretch.getStretchingQuantity().setValue(prismStretch);
            }
            PrismThickness globalPrismThick = autoMesh.getDefaultValues().get(PrismThickness.class);
            globalPrismThick.getRelativeOrAbsoluteOption().setToAbsolute();
            globalPrismThick.getAbsoluteSizeValue().setValueAndUnits(totalPrismThick, mUnit);

            double wallTargetSize = 0.095 * lenScale;
            double wallMinSize = 0.0052 * cRef;
            SurfaceCustomMeshControl wallCtrl = autoMesh.getCustomMeshControls().createSurfaceControl();
            wallCtrl.setPresentationName("Airframe_Wall_Refinement");
            wallCtrl.getGeometryObjects().setObjects(wallBnd.getPartSurfaceGroup().getObjects());
            wallCtrl.getCustomConditions().get(PartsTargetSurfaceSizeOption.class)
                    .setSelected(PartsTargetSurfaceSizeOption.Type.CUSTOM);
            wallCtrl.getCustomConditions().get(PartsMinimumSurfaceSizeOption.class)
                    .setSelected(PartsMinimumSurfaceSizeOption.Type.CUSTOM);
            wallCtrl.getCustomValues().get(PartsTargetSurfaceSize.class)
                    .getRelativeSizeScalar().setValue(wallTargetSize / baseSize * 100.0);
            // Physical minimum size ~0.50% chord (~1 element across the 0.5%c blunt TE base)
            wallCtrl.getCustomValues().get(PartsMinimumSurfaceSize.class)
                    .getRelativeSizeScalar().setValue(wallMinSize / baseSize * 100.0);
            // Airframe_Wall uses the exact global WALL_THICKNESS y+~1 prism defaults configured above;
            // Farfield_Sym_Coarse_NoPrism disables prisms on Symmetry and Freestream.
            PartsCustomizePrismMesh wallPrism = wallCtrl.getCustomConditions().get(PartsCustomizePrismMesh.class);
            wallPrism.getCustomPrismOptions().setSelected(PartsCustomPrismsOption.Type.PARENT);

            SurfaceCustomMeshControl farCtrl = autoMesh.getCustomMeshControls().createSurfaceControl();
            farCtrl.setPresentationName("Farfield_Sym_Coarse_NoPrism");
            List<PartSurface> nonWall = new ArrayList<>();
            nonWall.addAll(symBnd.getPartSurfaceGroup().getObjects());
            nonWall.addAll(fsBnd.getPartSurfaceGroup().getObjects());
            farCtrl.getGeometryObjects().setObjects(nonWall);
            farCtrl.getCustomConditions().get(PartsTargetSurfaceSizeOption.class)
                    .setSelected(PartsTargetSurfaceSizeOption.Type.CUSTOM);
            farCtrl.getCustomConditions().get(PartsMinimumSurfaceSizeOption.class)
                    .setSelected(PartsMinimumSurfaceSizeOption.Type.CUSTOM);
            farCtrl.getCustomValues().get(PartsTargetSurfaceSize.class)
                    .getRelativeSizeScalar().setValue(0.14 * rFar / baseSize * 100.0);
            farCtrl.getCustomValues().get(PartsMinimumSurfaceSize.class)
                    .getRelativeSizeScalar().setValue(0.06 * lenScale / baseSize * 100.0);
            farCtrl.getCustomConditions().get(PartsCustomizePrismMesh.class)
                    .getCustomPrismOptions().setSelected(PartsCustomPrismsOption.Type.DISABLE);

            double midAlphaRad = Math.toRadians(0.5 * (alphasDeg[0] + alphasDeg[alphasDeg.length - 1]));
            double wakeDist = Math.max(5.0 * cRef, 1.9 * airframeExtent);
            double wakeSize = 0.095 * lenScale;
            SurfaceCustomMeshControl wakeCtrl = autoMesh.getCustomMeshControls().createSurfaceControl();
            wakeCtrl.setPresentationName("Airframe_Wake_Refinement");
            wakeCtrl.getGeometryObjects().setObjects(wallBnd.getPartSurfaceGroup().getObjects());
            PartsWakeRefinementValuesManager wakeVals = null;
            PartsRemesherTetPolyWakeRefinementOption wakeOpt =
                    wakeCtrl.getCustomConditions().has(PartsRemesherTetPolyWakeRefinementOption.class);
            if (wakeOpt != null) {
                wakeOpt.setPartsWakeRefinementOption(true);
            }
            PartsWakeRefinementValuesManager maybeWakeVals =
                    wakeCtrl.getCustomValues().has(PartsWakeRefinementValuesManager.class);
            if (maybeWakeVals != null) {
                wakeVals = maybeWakeVals;
                wakeVals.getDirection().setComponents(Math.cos(midAlphaRad), 0.0, Math.sin(midAlphaRad));
                wakeVals.getDistance().setValueAndUnits(wakeDist, mUnit);
                wakeVals.getSpreadAngle().setValue(Math.toRadians(wakeSpreadDeg));
                wakeVals.getRelativeOrAbsoluteOption().setToAbsolute();
                wakeVals.getAbsoluteRefSize().getValue().setValueAndUnits(wakeSize, mUnit);
            } else {
                sim.println("INFO: PartsWakeRefinementValuesManager unavailable on surface control; wake refinement skipped cleanly.");
            }
            PartsRemesherTetPolyWakeRefinementSet wakeSet =
                    wakeCtrl.getCustomValues().has(PartsRemesherTetPolyWakeRefinementSet.class);
            if (wakeSet != null) {
                wakeSet.setGrowthRate(1.25);
            }

            sim.println(String.format(
                    "Meshing (QuadDom+Parallel+Poly WALL_THICKNESS, target<=%d): R_far=%.3f m, lenScale=%.4f m, base=%.4f m, wakeDist=%.2f m, wakeSpread=%.1f deg, wakeSize=%.4f m, h1=%.3e m (y+~%.2f), stretch=%.2f, layers=%d, tot_prism=%.4f m",
                    targetVolumeCells, rFar, lenScale, baseSize, wakeDist, wakeSpreadDeg, wakeSize, prismFirstLayer, targetYplus, prismStretch, numPrismLayers, totalPrismThick));
            autoMesh.execute();

            FvRepresentation fvRep = (FvRepresentation) sim.getRepresentationManager().getDefaultFvRepresentation();
            volumeCells = fvRep.getCellCount();
            long maxTargetCells = Math.min(maxVolumeCells, Math.round(1.15 * (double) targetVolumeCells));
            sim.println(String.format("Initial volume cell count: %d (lean target<=%d, recal_thresh=%d, cap=%d)",
                    volumeCells, targetVolumeCells, maxTargetCells, maxVolumeCells));
            if (volumeCells > maxTargetCells) {
                double scaleFactor = Math.pow((double) volumeCells / (double) targetVolumeCells, 1.0 / 2.35);
                baseSize *= scaleFactor;
                wakeSize *= scaleFactor;
                curvPts = Math.max(18.0, curvPts / Math.sqrt(scaleFactor));
                autoMesh.getDefaultValues().get(BaseSize.class).setValue(baseSize);
                surfCurv.setNumPointsAroundCircle(curvPts);
                if (wakeVals != null) {
                    wakeVals.getAbsoluteRefSize().getValue().setValueAndUnits(wakeSize, mUnit);
                }
                // Preserve physical blunt-TE resolution while target size scales naturally with baseSize
                wallCtrl.getCustomValues().get(PartsMinimumSurfaceSize.class)
                        .getRelativeSizeScalar().setValue(wallMinSize / baseSize * 100.0);
                farCtrl.getCustomValues().get(PartsTargetSurfaceSize.class)
                        .getRelativeSizeScalar().setValue(0.14 * rFar / baseSize * 100.0);
                farCtrl.getCustomValues().get(PartsMinimumSurfaceSize.class)
                        .getRelativeSizeScalar().setValue(0.06 * lenScale / baseSize * 100.0);
                sim.println(String.format("Coarsening mesh by %.3fx toward target=%d (new base=%.4f m, new wakeSize=%.4f m, curvPts=%.1f) and re-meshing ...",
                        scaleFactor, targetVolumeCells, baseSize, wakeSize, curvPts));
                autoMesh.execute();
                volumeCells = fvRep.getCellCount();
                sim.println(String.format("Post-calibration volume cell count: %d", volumeCells));
                if (volumeCells > maxVolumeCells) {
                    throw new RuntimeException("Volume cell count still exceeds cap: " + volumeCells + " > " + maxVolumeCells);
                }
            }

            double symTolY = 1.0e-5 * Math.max(cRef, 1.0e-3);
            double meanAbsNy = verifySymmetryBoundaryNormals(sim, symBnd, symTolY);
            double hemiRelErr = verifyHemisphereFreestreamArea(sim, fsBnd, rFar);
            double wetWallAreaHalfM2 = verifyWetWallPhysicalArea(sim, wallBnd, sRefFull);
            double meshSec = (System.nanoTime() - tMeshStart) * 1.0e-9;

            File meshDir = new File(meshOutDirStr);
            if (!meshDir.exists() && !meshDir.mkdirs()) {
                throw new RuntimeException("Failed to create mesh output directory: " + meshOutDirStr);
            }
            long interiorFaces = fvRep.getInteriorFaceCount();
            long wetWallFaces = countBoundaryFaces(sim, wallBnd, "_Check_Wall_Faces");
            long symFaces = countBoundaryFaces(sim, symBnd, "_Check_Sym_Faces");
            long fsFaces = countBoundaryFaces(sim, fsBnd, "_Check_FS_Faces");

            File auditJson = new File(meshDir, geomId + "_mesh_audit.json");
            writeMeshAuditJson(
                    auditJson, geomId, volumeCells, interiorFaces,
                    wetWallFaces, symFaces, fsFaces, maxVolumeCells,
                    wetWallAreaHalfM2, sRefFull,
                    rFar, lenScale, baseSize, wakeSpreadDeg,
                    targetYplus, prismFirstLayer, numPrismLayers, prismStretch, totalPrismThick,
                    meanAbsNy, hemiRelErr, meshSec);

            if (saveMeshSim) {
                File meshSim = new File(meshDir, geomId + "_meshed.sim");
                sim.saveState(meshSim.getAbsolutePath());
            }

            if (meshOnly) {

                try {
                    File isoPng = new File(meshDir, geomId + "_mesh_airframe_iso.png");
                    Scene isoSc = sim.getSceneManager().createScene("Mesh_ISO_" + geomId);
                    isoSc.initializeAndWait();
                    PartDisplayer isoPd = isoSc.getDisplayerManager().createPartDisplayer("Airframe_Mesh", -1, 1);
                    isoPd.setRepresentation(fvRep);
                    isoPd.getInputParts().setObjects(wallBnd);
                    isoPd.setSurface(true);
                    isoPd.setMesh(true);
                    isoSc.setViewOrientation(
                            new DoubleVector(new double[]{-1.1, 1.3, 0.85}),
                            new DoubleVector(new double[]{0.0, 0.0, 1.0}));
                    isoSc.resetCamera();
                    isoSc.printAndWait(isoPng, 1, 1600, 1000);

                    File symPng = new File(meshDir, geomId + "_mesh_sym_y0_zoom.png");
                    Scene symSc = sim.getSceneManager().createScene("Mesh_Sym_" + geomId);
                    symSc.initializeAndWait();
                    PartDisplayer symPd = symSc.getDisplayerManager().createPartDisplayer("Sym_Mesh", -1, 1);
                    symPd.setRepresentation(fvRep);
                    symPd.getInputParts().setObjects(Arrays.asList(symBnd, wallBnd));
                    symPd.setSurface(true);
                    symPd.setMesh(true);
                    CurrentView cv = symSc.getCurrentView();
                    cv.setInput(
                            new DoubleVector(new double[]{xRef, 0.0, zRef}),
                            new DoubleVector(new double[]{xRef, -4.0 * airframeExtent, zRef}),
                            new DoubleVector(new double[]{0.0, 0.0, 1.0}),
                            2.5 * cRef,
                            1);
                    symSc.printAndWait(symPng, 1, 1600, 1000);

                    File juncPng = new File(meshDir, geomId + "_mesh_junction_zoom.png");
                    Scene juncSc = sim.getSceneManager().createScene("Mesh_Junction_" + geomId);
                    juncSc.initializeAndWait();
                    PartDisplayer juncPd = juncSc.getDisplayerManager().createPartDisplayer("Junction_Mesh", -1, 1);
                    juncPd.setRepresentation(fvRep);
                    juncPd.getInputParts().setObjects(wallBnd);
                    juncPd.setSurface(true);
                    juncPd.setMesh(true);
                    CurrentView jcv = juncSc.getCurrentView();
                    jcv.setInput(
                            new DoubleVector(new double[]{xRef, 0.22 * airframeExtent, zRef}),
                            new DoubleVector(new double[]{xRef - 2.2 * airframeExtent, 2.4 * airframeExtent, zRef + 1.5 * airframeExtent}),
                            new DoubleVector(new double[]{0.0, 0.0, 1.0}),
                            1.3 * cRef,
                            1);
                    juncSc.printAndWait(juncPng, 1, 1600, 1000);

                    double yCut = 0.30 * airframeExtent;
                    PlaneSection wingSec = (PlaneSection) sim.getPartManager().createDerivedPart(PlaneSection.class);
                    wingSec.setPresentationName("Wing_Wake_Section_Y30");
                    wingSec.getInputParts().setObjects(region);
                    wingSec.getOriginCoordinate().setCoordinate(mUnit, mUnit, mUnit,
                            new DoubleVector(new double[]{xRef, yCut, zRef}));
                    wingSec.getOrientationCoordinate().setCoordinate(mUnit, mUnit, mUnit,
                            new DoubleVector(new double[]{0.0, 1.0, 0.0}));
                    File wakePng = new File(meshDir, geomId + "_mesh_wing_wake_section.png");
                    Scene wakeSc = sim.getSceneManager().createScene("Mesh_WingWake_" + geomId);
                    wakeSc.initializeAndWait();
                    PartDisplayer wakePd = wakeSc.getDisplayerManager().createPartDisplayer("WingWake_Mesh", -1, 1);
                    wakePd.setRepresentation(fvRep);
                    wakePd.getInputParts().setObjects(wingSec);
                    wakePd.setSurface(true);
                    wakePd.setMesh(true);
                    CurrentView wcv = wakeSc.getCurrentView();
                    wcv.setInput(
                            new DoubleVector(new double[]{xRef + 0.8 * cRef, yCut, zRef}),
                            new DoubleVector(new double[]{xRef + 0.8 * cRef, yCut - 4.0 * airframeExtent, zRef}),
                            new DoubleVector(new double[]{0.0, 0.0, 1.0}),
                            1.8 * cRef,
                            1);
                    wakeSc.printAndWait(wakePng, 1, 1600, 1000);
                } catch (Throwable vizEx) {
                    sim.println("WARN mesh PNG scene export skipped: " + vizEx.getMessage());
                }

                sim.println(String.format(
                        "=== MESH_ONLY DONE %s: cells=%d, interior=%d, wallFaces=%d, symFaces=%d, fsFaces=%d, mean|ny|=%.6f, hemiErr=%.4f, sec=%.1f ===",
                        geomId, volumeCells, interiorFaces, wetWallFaces, symFaces, fsFaces, meanAbsNy, hemiRelErr, meshSec));
                return;
            }
        }

        // 7. Physics Continuum: Segregated Ideal-Gas Flow + Sutherland + SA-RC + All-y+
        PhysicsContinuum phys = sim.getContinuumManager().createContinuum(PhysicsContinuum.class);
        phys.setPresentationName("Air_IdealGas_Segregated_SARC");
        phys.enable(ThreeDimensionalModel.class);
        phys.enable(SteadyModel.class);
        phys.enable(SingleComponentGasModel.class);
        phys.enable(SegregatedFlowModel.class);
        phys.enable(SegregatedFluidEnthalpyModel.class);
        phys.enable(IdealGasModel.class);
        phys.enable(TurbulentModel.class);
        phys.enable(RansTurbulenceModel.class);
        phys.enable(SpalartAllmarasTurbulence.class);
        phys.enable(SaTurbModel.class);
        phys.enable(SaAllYplusWallTreatment.class);
        SaTurbModel saModel = phys.getModelManager().getModel(SaTurbModel.class);
        saModel.getSaTurbCurvatureCorrectionOption().setSelected(SaTurbCurvatureCorrectionOption.Type.ON);

        Material air = ((SingleComponentGasModel) phys.getModelManager().getModel(SingleComponentGasModel.class)).getMaterial();
        air.getMaterialProperties().getMaterialProperty(DynamicViscosityProperty.class).setMethod(SutherlandLaw.class);
        SutherlandLaw suth = (SutherlandLaw) air.getMaterialProperties()
                .getMaterialProperty(DynamicViscosityProperty.class).getMethod();
        suth.getReferenceValue().setValue(1.716e-5);
        suth.getReferenceTemperature().setValue(273.15);
        suth.getSutherlandConstant().setValue(110.4);
        ConstantSpecificHeat cpProp = (ConstantSpecificHeat) air.getMaterialProperties()
                .getMaterialProperty(SpecificHeatProperty.class).getMethod();
        cpProp.getQuantity().setValue(1004.703);

        region.setContinuum(phys);
        List<Continuum> orphanContinua = new ArrayList<>();
        for (Continuum c : sim.getContinuumManager().getObjects()) {
            if (c instanceof PhysicsContinuum && c != phys) {
                orphanContinua.add(c);
            }
        }
        if (!orphanContinua.isEmpty()) {
            sim.getContinuumManager().removeObjects(orphanContinua);
        }
        phys.setPresentationName("Air_IdealGas_Segregated_SARC");
        // Gauge reference pressure = P_inf for optimal segregated SIMPLE conditioning
        phys.getReferenceValues().get(ReferencePressure.class).setValue(pInf);

        star.flow.MachNumberProfile fsMach = fsBnd.getValues().get(star.flow.MachNumberProfile.class);
        fsMach.getMethod(star.common.ConstantScalarProfileMethod.class).getQuantity().setValue(mach);
        StaticTemperatureProfile fsTemp = fsBnd.getValues().get(StaticTemperatureProfile.class);
        fsTemp.getMethod(star.common.ConstantScalarProfileMethod.class).getQuantity().setValue(tInf);
        star.flow.StaticPressureProfile fsPres = fsBnd.getValues().get(star.flow.StaticPressureProfile.class);
        fsPres.getMethod(star.common.ConstantScalarProfileMethod.class).getQuantity().setValue(0.0);
        TurbulentViscosityRatioProfile fsTvr = fsBnd.getValues().has(TurbulentViscosityRatioProfile.class);
        if (fsTvr != null) {
            fsTvr.getMethod(star.common.ConstantScalarProfileMethod.class).getQuantity().setValue(3.0);
        }
        star.flow.FlowDirectionProfile fsDir = fsBnd.getValues().get(star.flow.FlowDirectionProfile.class);
        wallBnd.getConditions().get(WallThermalOption.class).setSelected(WallThermalOption.Type.ADIABATIC);

        // 8. Field functions normalized by q_inf (${Pressure} is gauge pressure p - P_inf)
        UserFieldFunction cpFF = getOrCreateFF(sim, "DPanel_Cp", String.format(Locale.US, "${Pressure} / %.12e", qInf));
        cpFF.setPresentationName("DPanel_Cp");

        UserFieldFunction cfxFF = getOrCreateFF(sim, "DPanel_Cf_x", String.format(Locale.US, "$$WallShearStress[0] / %.12e", qInf));
        cfxFF.setPresentationName("DPanel_Cf_x");

        UserFieldFunction cfyFF = getOrCreateFF(sim, "DPanel_Cf_y", String.format(Locale.US, "$$WallShearStress[1] / %.12e", qInf));
        cfyFF.setPresentationName("DPanel_Cf_y");

        UserFieldFunction cfzFF = getOrCreateFF(sim, "DPanel_Cf_z", String.format(Locale.US, "$$WallShearStress[2] / %.12e", qInf));
        cfzFF.setPresentationName("DPanel_Cf_z");

        // 9. Force & Moment reports (S_ref_half = S_ref_full / 2.0, gauge p_ref = 0.0 -> exact full-aircraft coefficients)
        final double sRefHalfForReport = sRefFull / SYMMETRY_FACTOR;
        ForceCoefficientReport clRep = createForceCoeffReport(
                sim, "CL_Full", wallBnd, new double[]{0.0, 0.0, 1.0}, rhoInf, uInf, sRefHalfForReport, 0.0, ForceReportForceOption.Type.PRESSURE_AND_SHEAR);
        ForceCoefficientReport cdRep = createForceCoeffReport(
                sim, "CD_Full", wallBnd, new double[]{1.0, 0.0, 0.0}, rhoInf, uInf, sRefHalfForReport, 0.0, ForceReportForceOption.Type.PRESSURE_AND_SHEAR);
        ForceCoefficientReport cdPRep = createForceCoeffReport(
                sim, "CD_Pressure_Full", wallBnd, new double[]{1.0, 0.0, 0.0}, rhoInf, uInf, sRefHalfForReport, 0.0, ForceReportForceOption.Type.PRESSURE);
        ForceCoefficientReport cdFRep = createForceCoeffReport(
                sim, "CD_Friction_Full", wallBnd, new double[]{1.0, 0.0, 0.0}, rhoInf, uInf, sRefHalfForReport, 0.0, ForceReportForceOption.Type.SHEAR);

        MomentCoefficientReport cmyRep = sim.getReportManager().createReport(MomentCoefficientReport.class);
        cmyRep.setPresentationName("CMy_Full");
        cmyRep.getParts().setObjects(wallBnd);
        cmyRep.getDirection().setComponents(0.0, 1.0, 0.0);
        cmyRep.getOrigin().setComponentsAndUnits(xRef, yRef, zRef, mUnit);
        cmyRep.getReferenceDensity().setValue(rhoInf);
        cmyRep.getReferenceVelocity().setValue(uInf);
        cmyRep.getReferenceArea().setValue(sRefHalfForReport);
        cmyRep.getReferenceRadius().setValue(cRef);
        cmyRep.getReferencePressure().setValue(0.0);
        cmyRep.getForceOption().setSelected(ForceReportForceOption.Type.PRESSURE_AND_SHEAR);

        AreaAverageReport yPlusMeanRep = sim.getReportManager().createReport(AreaAverageReport.class);
        yPlusMeanRep.setPresentationName("Wall_Yplus_Mean");
        yPlusMeanRep.getParts().setObjects(wallBnd);
        yPlusMeanRep.setFieldFunction(sim.getFieldFunctionManager().getFunction("WallYplus"));

        MaxReport yPlusMaxRep = sim.getReportManager().createReport(MaxReport.class);
        yPlusMaxRep.setPresentationName("Wall_Yplus_Max");
        yPlusMaxRep.getParts().setObjects(wallBnd);
        yPlusMaxRep.setFieldFunction(sim.getFieldFunctionManager().getFunction("WallYplus"));

        MaxReport machMaxRep = sim.getReportManager().createReport(MaxReport.class);
        machMaxRep.setPresentationName("Local_Mach_Max");
        machMaxRep.getParts().setObjects(region);
        machMaxRep.setFieldFunction(sim.getFieldFunctionManager().getFunction("MachNumber"));

        SegregatedFlowModel segFlowModel = phys.getModelManager().getModel(SegregatedFlowModel.class);
        SegregatedFluidEnthalpyModel segEnergyModel = phys.getModelManager().getModel(SegregatedFluidEnthalpyModel.class);
        SegregatedFlowSolver segSolver = sim.getSolverManager().getSolver(SegregatedFlowSolver.class);
        segSolver.setContinuityInitialization(false);
        segSolver.setBadCellRobustnessTreatment(true);
        segSolver.getVelocitySolver().setUseDynamicLocalUrf(true);
        SegregatedEnergySolver energySolver = sim.getSolverManager().getSolver(SegregatedEnergySolver.class);
        SaTurbSolver saSolver = sim.getSolverManager().getSolver(SaTurbSolver.class);
        StepStoppingCriterion stepStop =
                (StepStoppingCriterion) sim.getSolverStoppingCriterionManager().getSolverStoppingCriterion("Maximum Steps");

        // 10. Solve AoA sequence with 60-step FIRST_ORDER startup ramp on k=0 and warm-start continuation on k>=1
        for (int k = 0; k < caseIds.length; k++) {
            String cid = caseIds[k];
            double alphaDeg = alphasDeg[k];
            File outDir = outDirs[k];
            double alphaRad = Math.toRadians(alphaDeg);
            double cosA = Math.cos(alphaRad);
            double sinA = Math.sin(alphaRad);

            fsDir.getMethod(star.common.ConstantVectorProfileMethod.class).getQuantity()
                    .setComponents(cosA, 0.0, sinA);
            clRep.getDirection().setComponents(-sinA, 0.0, cosA);
            cdRep.getDirection().setComponents(cosA, 0.0, sinA);
            cdPRep.getDirection().setComponents(cosA, 0.0, sinA);
            cdFRep.getDirection().setComponents(cosA, 0.0, sinA);

            if (k == 0) {
                phys.getInitialConditions().get(star.flow.VelocityProfile.class)
                        .getMethod(star.common.ConstantVectorProfileMethod.class).getQuantity()
                        .setComponents(uInf * cosA, 0.0, uInf * sinA);
                phys.getInitialConditions().get(StaticTemperatureProfile.class)
                        .getMethod(star.common.ConstantScalarProfileMethod.class).getQuantity().setValue(tInf);
                InitialPressureProfile initPres = phys.getInitialConditions().has(InitialPressureProfile.class);
                if (initPres != null) {
                    initPres.getMethod(star.common.ConstantScalarProfileMethod.class).getQuantity().setValue(0.0);
                }
                TurbulentViscosityRatioProfile initTvr = phys.getInitialConditions().has(TurbulentViscosityRatioProfile.class);
                if (initTvr != null) {
                    initTvr.getMethod(star.common.ConstantScalarProfileMethod.class).getQuantity().setValue(3.0);
                }
                sim.getSolution().initializeSolution();

                // 60-step FIRST_ORDER viscous-sublayer startup ramp BEFORE creating SECOND_ORDER monitors
                stepStop.setMaximumNumberSteps(maxIters + 200);
                segFlowModel.getUpwindOption().setSelected(FlowUpwindOption.Type.FIRST_ORDER);
                segEnergyModel.getConvectiveFluxOption().setSelected(ConvectiveFluxOption.Type.FIRST_ORDER);
                segSolver.getVelocitySolver().setUrf(0.40);
                segSolver.getPressureSolver().setUrf(0.15);
                energySolver.setFluidUrf(0.65);
                saSolver.setUrf(0.50);
                sim.println("=== STARTUP RAMP Stage A: 30 iters FIRST_ORDER (URF v=0.40, p=0.15, E=0.65, SA=0.50) ===");
                sim.getSimulationIterator().step(30);

                segSolver.getVelocitySolver().setUrf(0.55);
                segSolver.getPressureSolver().setUrf(0.22);
                energySolver.setFluidUrf(0.75);
                saSolver.setUrf(0.65);
                sim.println("=== STARTUP RAMP Stage B: 30 iters FIRST_ORDER (URF v=0.55, p=0.22, E=0.75, SA=0.65) ===");
                sim.getSimulationIterator().step(30);
            }

            // Switch to strict SECOND_ORDER production discretization for all monitored iterations
            segFlowModel.getUpwindOption().setSelected(FlowUpwindOption.Type.SECOND_ORDER);
            segEnergyModel.getConvectiveFluxOption().setSelected(ConvectiveFluxOption.Type.SECOND_ORDER);
            segSolver.getVelocitySolver().setUrf(0.60);
            segSolver.getPressureSolver().setUrf(0.25);
            energySolver.setFluidUrf(0.80);
            saSolver.setUrf(0.65);

            // Fresh per-AoA monitors for unified DPanel L1 sliding-window-mean convergence & 50-step averaging
            ReportMonitor clMon = clRep.createMonitor();
            clMon.setPresentationName("CL_Mon_k" + k);
            ReportMonitor cdMon = cdRep.createMonitor();
            cdMon.setPresentationName("CD_Mon_k" + k);
            ReportMonitor cdPMon = cdPRep.createMonitor();
            cdPMon.setPresentationName("CDP_Mon_k" + k);
            ReportMonitor cdFMon = cdFRep.createMonitor();
            cdFMon.setPresentationName("CDF_Mon_k" + k);
            ReportMonitor cmyMon = cmyRep.createMonitor();
            cmyMon.setPresentationName("CMy_Mon_k" + k);

            int startIter = sim.getSimulationIterator().getCurrentIteration();
            int targetEndIter = startIter + maxIters;
            stepStop.setMaximumNumberSteps(targetEndIter + 80);

            int minSpan = avgIters + Math.max(0, l1WindowCount - 1) * chunkIters;
            int minWarmup = Math.min(maxIters, Math.max(minSpan, (k == 0) ? 180 : 120));

            sim.println(String.format(
                    "=== SOLVE [%d/%d] %s: alpha=%.2f deg (Segregated 2nd-order, startIter=%d, budget=%d, L1=[CL<=%.1e, CD<=%.1e, CMy<=%.1e], win=%d x avg=%d) ===",
                    k + 1, caseIds.length, cid, alphaDeg, startIter, maxIters, l1TolCl, l1TolCd, l1TolCmy, l1WindowCount, avgIters));

            if (minWarmup > 0) {
                sim.getSimulationIterator().step(minWarmup);
            }
            boolean convergedL1 = checkUnifiedL1(
                    clMon, cdMon, cmyMon, avgIters, l1WindowCount, chunkIters, l1TolCl, l1TolCd, l1TolCmy);
            while (!convergedL1 && sim.getSimulationIterator().getCurrentIteration() < targetEndIter) {
                int prevIter = sim.getSimulationIterator().getCurrentIteration();
                int rem = targetEndIter - prevIter;
                sim.getSimulationIterator().step(Math.min(chunkIters, rem));
                if (sim.getSimulationIterator().getCurrentIteration() <= prevIter) {
                    break;
                }
                convergedL1 = checkUnifiedL1(
                        clMon, cdMon, cmyMon, avgIters, l1WindowCount, chunkIters, l1TolCl, l1TolCd, l1TolCmy);
            }

            double[] clH = safeMonitorValues(clMon);
            double[] cdH = safeMonitorValues(cdMon);
            double[] cmH = safeMonitorValues(cmyMon);
            double clMean = windowMean(clH, avgIters, clRep.getReportMonitorValue());
            double cdMean = windowMean(cdH, avgIters, cdRep.getReportMonitorValue());
            double cmyMean = windowMean(cmH, avgIters, cmyRep.getReportMonitorValue());
            double clInst = lastValue(clH, clRep.getReportMonitorValue());
            double cdInst = lastValue(cdH, cdRep.getReportMonitorValue());
            double cmyInst = lastValue(cmH, cmyRep.getReportMonitorValue());

            boolean needsPhaseAvg =
                    Math.abs(clInst - clMean) > l1TolCl
                    || Math.abs(cdInst - cdMean) > l1TolCd
                    || Math.abs(cmyInst - cmyMean) > l1TolCmy;
            int surfaceSamples = needsPhaseAvg ? 5 : 1;

            File rawTableCsv = new File(outDir, cid + "_wall_raw.csv");
            File outWallCsv = new File(outDir, cid + "_wall_surface.csv");
            WallSurfaceStats wallStats = exportWetWallSurfaceCsv(
                    sim, wallBnd, cpFF, cfxFF, cfyFF, cfzFF, rawTableCsv, outWallCsv, surfaceSamples, 10);
            int wetWallFaceCount = wallStats.faceCount;

            // Recompute final 50-step window stats after any phase-averaging steps so loads & surface align
            clH = safeMonitorValues(clMon);
            cdH = safeMonitorValues(cdMon);
            double[] cdPH = safeMonitorValues(cdPMon);
            double[] cdFH = safeMonitorValues(cdFMon);
            cmH = safeMonitorValues(cmyMon);

            clMean = windowMean(clH, avgIters, clRep.getReportMonitorValue());
            cdMean = windowMean(cdH, avgIters, cdRep.getReportMonitorValue());
            double cdPMean = windowMean(cdPH, avgIters, cdPRep.getReportMonitorValue());
            double cdFMean = windowMean(cdFH, avgIters, cdFRep.getReportMonitorValue());
            cmyMean = windowMean(cmH, avgIters, cmyRep.getReportMonitorValue());

            clInst = lastValue(clH, clRep.getReportMonitorValue());
            cdInst = lastValue(cdH, cdRep.getReportMonitorValue());
            double cdPInst = lastValue(cdPH, cdPRep.getReportMonitorValue());
            double cdFInst = lastValue(cdFH, cdFRep.getReportMonitorValue());
            cmyInst = lastValue(cmH, cmyRep.getReportMonitorValue());

            double rangeCl = windowMeanRange(clH, avgIters, l1WindowCount, chunkIters);
            double rangeCd = windowMeanRange(cdH, avgIters, l1WindowCount, chunkIters);
            double rangeCmy = windowMeanRange(cmH, avgIters, l1WindowCount, chunkIters);
            double stdCl = windowStd(clH, avgIters);
            double stdCd = windowStd(cdH, avgIters);
            double stdCmy = windowStd(cmH, avgIters);
            int finalIter = sim.getSimulationIterator().getCurrentIteration();
            int sweepIters = finalIter - startIter;
            double yPlusMean = yPlusMeanRep.getReportMonitorValue();
            double yPlusMax = yPlusMaxRep.getReportMonitorValue();
            double machMax = machMaxRep.getReportMonitorValue();
            double q995Mach = computeVolumeMachQuantile(sim, region, outDir, cid, 0.995, machMax);

            File loadsJson = new File(outDir, cid + "_loads.json");
            writeLoadsJson(loadsJson, cid, geomId, alphaDeg, mach, reynolds,
                    pInf, tInf, rhoInf, uInf, muInf, qInf,
                    sRefFull, cRef, xRef, yRef, zRef,
                    finalIter, sweepIters, maxIters, convergedL1,
                    avgIters, l1WindowCount, l1TolCl, l1TolCd, l1TolCmy,
                    rangeCl, rangeCd, rangeCmy, stdCl, stdCd, stdCmy,
                    surfaceSamples,
                    clMean, cdMean, cdPMean, cdFMean, cmyMean,
                    clInst, cdInst, cdPInst, cdFInst, cmyInst,
                    targetYplus, yPlusMean, yPlusMax, wallStats, q995Mach, machMax,
                    volumeCells, wetWallFaceCount,
                    outWallCsv.getName());

            sim.println(String.format(
                    "=== DONE %s: sweep_iters=%d, L1=%s (dCL=%.2e, dCD=%.2e, dCMy=%.2e), surfAvg=%d, CL=%.5f, CD=%.5f (p=%.5f, f=%.5f), CMy=%.5f, y+mean=%.3f (buf3_30=%.2f%%, q99=%.2f), q995M=%.4f, cells=%d, wallFaces=%d ===",
                    cid, sweepIters, convergedL1, rangeCl, rangeCd, rangeCmy, surfaceSamples,
                    clMean, cdMean, cdPMean, cdFMean, cmyMean, yPlusMean,
                    100.0 * wallStats.areaFracBuffer3To30, wallStats.q99Yplus,
                    q995Mach, volumeCells, wetWallFaceCount));

            // Remove temporary per-AoA monitors before next angle
            sim.getMonitorManager().removeObjects(Arrays.asList(clMon, cdMon, cdPMon, cdFMon, cmyMon));
        }

        if (saveSim) {
            File simFile = new File(outDirs[outDirs.length - 1], geomId + ".sim");
            sim.saveState(simFile.getAbsolutePath());
        }
    }

    private static GeometryPart findNewPart(Simulation sim, Set<GeometryPart> before, String label) {
        for (GeometryPart p : sim.getGeometryPartManager().getParts()) {
            if (!before.contains(p)) {
                return p;
            }
        }
        throw new RuntimeException("Boolean mesh operation produced no new GeometryPart for " + label);
    }

    private static ForceCoefficientReport createForceCoeffReport(
            Simulation sim,
            String name,
            Boundary wallBnd,
            double[] dir,
            double rhoInf,
            double uInf,
            double sRefHalf,
            double pInf,
            ForceReportForceOption.Type forceOpt) {
        ForceCoefficientReport rep = sim.getReportManager().createReport(ForceCoefficientReport.class);
        rep.setPresentationName(name);
        rep.getParts().setObjects(wallBnd);
        rep.getDirection().setComponents(dir[0], dir[1], dir[2]);
        rep.getReferenceDensity().setValue(rhoInf);
        rep.getReferenceVelocity().setValue(uInf);
        rep.getReferenceArea().setValue(sRefHalf);
        rep.getReferencePressure().setValue(pInf);
        rep.getForceOption().setSelected(forceOpt);
        return rep;
    }

    private static UserFieldFunction getOrCreateFF(Simulation sim, String name, String def) {
        if (sim.getFieldFunctionManager().has(name)) {
            return (UserFieldFunction) sim.getFieldFunctionManager().getFunction(name);
        }
        UserFieldFunction ff = sim.getFieldFunctionManager().createFieldFunction();
        ff.setFunctionName(name);
        ff.setDefinition(def);
        return ff;
    }

    private static star.common.Representation pickClassificationRep(Simulation sim) {
        star.common.RepresentationManager rm = sim.getRepresentationManager();
        if (rm.hasSingleSurfaceRep() != null) {
            return rm.getSingleSurfaceRep();
        }
        if (rm.has("Geometry")) {
            return (star.common.Representation) rm.getObject("Geometry");
        }
        return rm.getNewestRep();
    }

    private static double evalSumReport(Simulation sim, Boundary bnd, FieldFunction ff, String repName, star.common.Representation rep) {
        SumReport r = sim.getReportManager().createReport(SumReport.class);
        r.setPresentationName(repName);
        if (rep != null) {
            r.setRepresentation(rep);
        }
        r.getParts().setObjects(bnd);
        r.setFieldFunction(ff);
        return r.getReportMonitorValue();
    }

    private static double evalAreaAvgReport(Simulation sim, Boundary bnd, FieldFunction ff, String repName, star.common.Representation rep) {
        AreaAverageReport r = sim.getReportManager().createReport(AreaAverageReport.class);
        r.setPresentationName(repName);
        if (rep != null) {
            r.setRepresentation(rep);
        }
        r.getParts().setObjects(bnd);
        r.setFieldFunction(ff);
        return r.getReportMonitorValue();
    }

    private static double evalMaxReport(Simulation sim, Boundary bnd, FieldFunction ff, String repName, star.common.Representation rep) {
        MaxReport r = sim.getReportManager().createReport(MaxReport.class);
        r.setPresentationName(repName);
        if (rep != null) {
            r.setRepresentation(rep);
        }
        r.getParts().setObjects(bnd);
        r.setFieldFunction(ff);
        return r.getReportMonitorValue();
    }

    private static double verifySymmetryBoundaryNormals(Simulation sim, Boundary symBnd, double symTolY) {
        AreaAverageReport absNyRep = sim.getReportManager().createReport(AreaAverageReport.class);
        absNyRep.setPresentationName("_Check_Sym_Ny");
        absNyRep.getParts().setObjects(symBnd);
        UserFieldFunction absNyFF = sim.getFieldFunctionManager().createFieldFunction();
        absNyFF.setFunctionName("_Check_Abs_Ny");
        absNyFF.setDefinition("abs($$Area[1]) / max(mag($$Area), 1e-30)");
        absNyRep.setFieldFunction(absNyFF);
        double meanAbsNy = absNyRep.getReportMonitorValue();
        sim.println(String.format("Symmetry plane check: mean |n_y| = %.6f (tolY=%.3e)", meanAbsNy, symTolY));
        if (meanAbsNy <= 0.999) {
            throw new RuntimeException("Symmetry boundary failed |n_y| > 0.999 check: mean |n_y| = " + meanAbsNy);
        }
        return meanAbsNy;
    }

    private static double verifyHemisphereFreestreamArea(Simulation sim, Boundary fsBnd, double rFar) {
        SumReport areaSumRep = sim.getReportManager().createReport(SumReport.class);
        areaSumRep.setPresentationName("_Check_Hemisphere_Area");
        areaSumRep.getParts().setObjects(fsBnd);
        UserFieldFunction areaMagFF = sim.getFieldFunctionManager().createFieldFunction();
        areaMagFF.setFunctionName("_Check_Area_Mag");
        areaMagFF.setDefinition("mag($$Area)");
        areaSumRep.setFieldFunction(areaMagFF);
        double measured = areaSumRep.getReportMonitorValue();
        double expected = 2.0 * Math.PI * rFar * rFar;
        double relErr = Math.abs(measured - expected) / Math.max(expected, 1e-12);
        sim.println(String.format(
                "Hemisphere freestream area check: measured=%.3f m2, expected=%.3f m2 (rel_err=%.4f)",
                measured, expected, relErr));
        if (relErr > 0.05) {
            throw new RuntimeException(String.format(
                    "Freestream hemisphere area mismatch: measured=%.3f, expected=%.3f (rel_err=%.4f)",
                    measured, expected, relErr));
        }
        return relErr;
    }

    private static double verifyWetWallPhysicalArea(Simulation sim, Boundary wallBnd, double sRefFull) {
        SumReport areaSumRep = sim.getReportManager().createReport(SumReport.class);
        areaSumRep.setPresentationName("_Check_WetWall_Area");
        areaSumRep.getParts().setObjects(wallBnd);
        UserFieldFunction areaMagFF = sim.getFieldFunctionManager().has("_Check_Area_Mag")
                ? (UserFieldFunction) sim.getFieldFunctionManager().getFunction("_Check_Area_Mag")
                : sim.getFieldFunctionManager().createFieldFunction();
        areaMagFF.setFunctionName("_Check_Area_Mag");
        areaMagFF.setDefinition("mag($$Area)");
        areaSumRep.setFieldFunction(areaMagFF);
        double measured = areaSumRep.getReportMonitorValue();
        double minExpected = 0.20 * sRefFull;
        double maxExpected = 15.0 * sRefFull;
        sim.println(String.format(
                "Wet-wall half physical area check: measured=%.4f m2 (S_ref_full=%.4f m2, allowed=[%.4f, %.4f])",
                measured, sRefFull, minExpected, maxExpected));
        if (!(measured >= minExpected && measured <= maxExpected)) {
            throw new RuntimeException(String.format(
                    "Wet-wall half area out of SI meter range (check STEP units!): measured=%.4e m2, S_ref_full=%.4e m2",
                    measured, sRefFull));
        }
        return measured;
    }

    private static long countBoundaryFaces(Simulation sim, Boundary bnd, String name) {
        UserFieldFunction oneFF = sim.getFieldFunctionManager().has(name + "_FF")
                ? (UserFieldFunction) sim.getFieldFunctionManager().getFunction(name + "_FF")
                : sim.getFieldFunctionManager().createFieldFunction();
        oneFF.setFunctionName(name + "_FF");
        oneFF.setDefinition("1.0");
        SumReport cntRep = sim.getReportManager().createReport(SumReport.class);
        cntRep.setPresentationName(name);
        cntRep.getParts().setObjects(bnd);
        cntRep.setFieldFunction(oneFF);
        return Math.round(cntRep.getReportMonitorValue());
    }

    private static void writeMeshAuditJson(
            File outFile,
            String geomId,
            long volumeCells,
            long interiorFaces,
            long wetWallFaces,
            long symFaces,
            long fsFaces,
            long maxCellsCap,
            double wetWallAreaHalfM2,
            double sRefFullM2,
            double rFar,
            double lenScale,
            double baseSize,
            double wakeSpreadDeg,
            double targetYplus,
            double prismFirstLayer,
            int prismLayers,
            double prismStretch,
            double prismTotalThick,
            double symMeanAbsNy,
            double hemiRelErr,
            double meshSec) {
        String json = String.format(Locale.US,
                "{\n"
                        + "  \"schema\": \"dpanel.sa_rans_mesh_audit.v2\",\n"
                        + "  \"geom_id\": \"%s\",\n"
                        + "  \"volume_cell_count\": %d,\n"
                        + "  \"interior_face_count\": %d,\n"
                        + "  \"wet_wall_face_count\": %d,\n"
                        + "  \"symmetry_face_count\": %d,\n"
                        + "  \"freestream_face_count\": %d,\n"
                        + "  \"max_cells_cap\": %d,\n"
                        + "  \"wet_wall_area_half_m2\": %.6f,\n"
                        + "  \"s_ref_full_m2\": %.6f,\n"
                        + "  \"r_far_m\": %.6f,\n"
                        + "  \"len_scale_m\": %.6f,\n"
                        + "  \"base_size_m\": %.6f,\n"
                        + "  \"wake_spread_deg\": %.2f,\n"
                        + "  \"target_yplus\": %.2f,\n"
                        + "  \"prism_first_layer_m\": %.8e,\n"
                        + "  \"prism_layers\": %d,\n"
                        + "  \"prism_stretch\": %.4f,\n"
                        + "  \"prism_total_thickness_m\": %.6f,\n"
                        + "  \"symmetry_mean_abs_ny\": %.8f,\n"
                        + "  \"hemisphere_area_rel_err\": %.6f,\n"
                        + "  \"meshing_seconds\": %.2f\n"
                        + "}\n",
                geomId, volumeCells, interiorFaces,
                wetWallFaces, symFaces, fsFaces, maxCellsCap,
                wetWallAreaHalfM2, sRefFullM2,
                rFar, lenScale, baseSize, wakeSpreadDeg,
                targetYplus, prismFirstLayer, prismLayers, prismStretch, prismTotalThick,
                symMeanAbsNy, hemiRelErr, meshSec);
        try (BufferedWriter bw = new BufferedWriter(new FileWriter(outFile))) {
            bw.write(json);
        } catch (IOException e) {
            throw new RuntimeException("Failed writing mesh audit JSON: " + e.getMessage(), e);
        }
    }

    private static double[] safeMonitorValues(ReportMonitor mon) {
        double[] vals = mon.getAllYValues();
        return (vals == null) ? new double[0] : vals;
    }

    private static double lastValue(double[] arr, double fallback) {
        return (arr.length > 0) ? arr[arr.length - 1] : fallback;
    }

    private static double windowMean(double[] arr, int window, double fallback) {
        if (arr.length == 0) {
            return fallback;
        }
        int n = Math.min(Math.max(1, window), arr.length);
        double sum = 0.0;
        for (int i = arr.length - n; i < arr.length; i++) {
            sum += arr[i];
        }
        return sum / (double) n;
    }

    private static double windowStd(double[] arr, int window) {
        if (arr.length < 2) {
            return Double.POSITIVE_INFINITY;
        }
        int n = Math.min(Math.max(2, window), arr.length);
        int start = arr.length - n;
        double sum = 0.0;
        for (int i = start; i < arr.length; i++) {
            sum += arr[i];
        }
        double mean = sum / (double) n;
        double var = 0.0;
        for (int i = start; i < arr.length; i++) {
            double d = arr[i] - mean;
            var += d * d;
        }
        return Math.sqrt(var / (double) n);
    }

    private static double windowMeanRange(double[] arr, int avgWindow, int nStates, int stride) {
        int needed = avgWindow + Math.max(0, nStates - 1) * stride;
        if (arr.length < needed) {
            return Double.POSITIVE_INFINITY;
        }
        double mn = Double.POSITIVE_INFINITY;
        double mx = Double.NEGATIVE_INFINITY;
        for (int s = 0; s < nStates; s++) {
            int endIdx = arr.length - s * stride;
            int startIdx = endIdx - avgWindow;
            double sum = 0.0;
            for (int i = startIdx; i < endIdx; i++) {
                sum += arr[i];
            }
            double m = sum / (double) avgWindow;
            if (m < mn) mn = m;
            if (m > mx) mx = m;
        }
        return mx - mn;
    }

    private static boolean checkUnifiedL1(
            ReportMonitor clMon,
            ReportMonitor cdMon,
            ReportMonitor cmyMon,
            int avgWindow,
            int nStates,
            int stride,
            double tolCl,
            double tolCd,
            double tolCmy) {
        double[] clH = safeMonitorValues(clMon);
        double[] cdH = safeMonitorValues(cdMon);
        double[] cmH = safeMonitorValues(cmyMon);
        int needed = avgWindow + Math.max(0, nStates - 1) * stride;
        if (clH.length < needed || cdH.length < needed || cmH.length < needed) {
            return false;
        }
        double rCl = windowMeanRange(clH, avgWindow, nStates, stride);
        double rCd = windowMeanRange(cdH, avgWindow, nStates, stride);
        double rCm = windowMeanRange(cmH, avgWindow, nStates, stride);
        double sCl = windowStd(clH, avgWindow);
        double sCd = windowStd(cdH, avgWindow);
        double sCm = windowStd(cmH, avgWindow);
        return (rCl <= tolCl && rCd <= tolCd && rCm <= tolCmy
                && sCl <= 3.0 * tolCl && sCd <= 3.0 * tolCd && sCm <= 3.0 * tolCmy);
    }

    private static class WallSurfaceStats {
        final int faceCount;
        final double areaFracLt1;
        final double areaFrac1To3;
        final double areaFracBuffer3To30;
        final double areaFracGt30;
        final double q50Yplus;
        final double q95Yplus;
        final double q99Yplus;

        WallSurfaceStats(
                int faceCount,
                double areaFracLt1,
                double areaFrac1To3,
                double areaFracBuffer3To30,
                double areaFracGt30,
                double q50Yplus,
                double q95Yplus,
                double q99Yplus) {
            this.faceCount = faceCount;
            this.areaFracLt1 = areaFracLt1;
            this.areaFrac1To3 = areaFrac1To3;
            this.areaFracBuffer3To30 = areaFracBuffer3To30;
            this.areaFracGt30 = areaFracGt30;
            this.q50Yplus = q50Yplus;
            this.q95Yplus = q95Yplus;
            this.q99Yplus = q99Yplus;
        }
    }

    private static double weightedQuantile(double[][] ypAreaPairs, double totalArea, double q) {
        if (ypAreaPairs.length == 0 || totalArea <= 0.0) {
            return 0.0;
        }
        double target = q * totalArea;
        double cum = 0.0;
        for (int i = 0; i < ypAreaPairs.length; i++) {
            cum += ypAreaPairs[i][1];
            if (cum >= target) {
                return ypAreaPairs[i][0];
            }
        }
        return ypAreaPairs[ypAreaPairs.length - 1][0];
    }

    private static WallSurfaceStats exportWetWallSurfaceCsv(
            Simulation sim,
            Boundary wallBnd,
            FieldFunction cpFF,
            FieldFunction cfxFF,
            FieldFunction cfyFF,
            FieldFunction cfzFF,
            File rawCsv,
            File cleanCsv,
            int nSamples,
            int sampleStride) {
        int samples = Math.max(1, nSamples);
        XyzInternalTable tbl = sim.getTableManager().createTable(XyzInternalTable.class);
        tbl.setPresentationName("WetWall_Export_" + cleanCsv.getName());
        tbl.getParts().setObjects(wallBnd);

        FieldFunction areaVec = sim.getFieldFunctionManager().getFunction("Area");
        FieldFunction posFn = sim.getFieldFunctionManager().getFunction("Position");
        FieldFunction wallYpFn = sim.getFieldFunctionManager().getFunction("WallYplus");
        tbl.setFieldFunctions(new NeoObjectVector(new Object[]{
                posFn.getComponentFunction(0),
                posFn.getComponentFunction(1),
                posFn.getComponentFunction(2),
                areaVec.getComponentFunction(0),
                areaVec.getComponentFunction(1),
                areaVec.getComponentFunction(2),
                cpFF, cfxFF, cfyFF, cfzFF, wallYpFn
        }));

        List<double[]> geomRows = new ArrayList<>(65536);
        double[] cpSum = null;
        double[] cfxSum = null;
        double[] cfySum = null;
        double[] cfzSum = null;
        double[] ypSum = null;
        int nValid = 0;

        for (int s = 0; s < samples; s++) {
            if (s > 0) {
                sim.getSimulationIterator().step(sampleStride);
            }
            tbl.extract();
            tbl.export(rawCsv.getAbsolutePath(), ",");
            List<double[]> sampleVals = new ArrayList<>(geomRows.isEmpty() ? 65536 : geomRows.size());
            try (BufferedReader br = new BufferedReader(new FileReader(rawCsv))) {
                String header = br.readLine();
                if (header == null) {
                    throw new RuntimeException("Empty raw wall surface export: " + rawCsv);
                }
                String line;
                while ((line = br.readLine()) != null) {
                    line = line.trim();
                    if (line.isEmpty()) continue;
                    String[] parts = line.split(",");
                    if (parts.length < 11) continue;
                    double ax = Double.parseDouble(parts[3].trim());
                    double ay = Double.parseDouble(parts[4].trim());
                    double az = Double.parseDouble(parts[5].trim());
                    double area = Math.sqrt(ax * ax + ay * ay + az * az);
                    if (area <= 1.0e-18) continue;
                    if (s == 0) {
                        double x = Double.parseDouble(parts[0].trim());
                        double y = Double.parseDouble(parts[1].trim());
                        double z = Double.parseDouble(parts[2].trim());
                        geomRows.add(new double[]{x, y, z, area, ax / area, ay / area, az / area});
                    }
                    sampleVals.add(new double[]{
                            Double.parseDouble(parts[6].trim()),
                            Double.parseDouble(parts[7].trim()),
                            Double.parseDouble(parts[8].trim()),
                            Double.parseDouble(parts[9].trim()),
                            Double.parseDouble(parts[10].trim())
                    });
                }
            } catch (IOException e) {
                throw new RuntimeException("Failed reading raw wall surface CSV: " + e.getMessage(), e);
            }
            if (sampleVals.isEmpty()) {
                throw new RuntimeException("Zero wet-wall faces exported to " + cleanCsv);
            }
            if (s == 0) {
                nValid = geomRows.size();
                cpSum = new double[nValid];
                cfxSum = new double[nValid];
                cfySum = new double[nValid];
                cfzSum = new double[nValid];
                ypSum = new double[nValid];
            } else if (sampleVals.size() != nValid) {
                throw new RuntimeException("Wet-wall face count changed during phase averaging: " + sampleVals.size() + " != " + nValid);
            }
            for (int i = 0; i < nValid; i++) {
                double[] v = sampleVals.get(i);
                cpSum[i] += v[0];
                cfxSum[i] += v[1];
                cfySum[i] += v[2];
                cfzSum[i] += v[3];
                ypSum[i] += v[4];
            }
        }
        sim.getTableManager().removeObjects(Collections.singletonList(tbl));
        rawCsv.delete();

        double invS = 1.0 / (double) samples;
        double totalArea = 0.0;
        double areaLt1 = 0.0;
        double area1To3 = 0.0;
        double areaBuf = 0.0;
        double areaGt30 = 0.0;
        double[][] ypAreaPairs = new double[nValid][2];
        try (BufferedWriter bw = new BufferedWriter(new FileWriter(cleanCsv))) {
            bw.write("x,y,z,area,nx,ny,nz,Cp,Cf_x,Cf_y,Cf_z,yplus\n");
            for (int i = 0; i < nValid; i++) {
                double[] g = geomRows.get(i);
                double a = g[3];
                double yp = ypSum[i] * invS;
                totalArea += a;
                if (yp < 1.0) {
                    areaLt1 += a;
                } else if (yp < 3.0) {
                    area1To3 += a;
                } else if (yp <= 30.0) {
                    areaBuf += a;
                } else {
                    areaGt30 += a;
                }
                ypAreaPairs[i][0] = yp;
                ypAreaPairs[i][1] = a;
                bw.write(String.format(Locale.US,
                        "%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e\n",
                        g[0], g[1], g[2], a, g[4], g[5], g[6],
                        cpSum[i] * invS, cfxSum[i] * invS, cfySum[i] * invS, cfzSum[i] * invS, yp));
            }
        } catch (IOException e) {
            throw new RuntimeException("Failed writing wall surface CSV: " + e.getMessage(), e);
        }
        Arrays.sort(ypAreaPairs, java.util.Comparator.comparingDouble(p -> p[0]));
        double invA = (totalArea > 0.0) ? (1.0 / totalArea) : 0.0;
        return new WallSurfaceStats(
                nValid,
                areaLt1 * invA,
                area1To3 * invA,
                areaBuf * invA,
                areaGt30 * invA,
                weightedQuantile(ypAreaPairs, totalArea, 0.50),
                weightedQuantile(ypAreaPairs, totalArea, 0.95),
                weightedQuantile(ypAreaPairs, totalArea, 0.99));
    }

    private static double computeVolumeMachQuantile(
            Simulation sim, Region region, File outDir, String caseId, double q, double fallbackMax) {
        try {
            File tmpCsv = new File(outDir, caseId + "_mach_tmp.csv");
            XyzInternalTable tbl = sim.getTableManager().createTable(XyzInternalTable.class);
            tbl.setPresentationName("Mach_Quantile_" + caseId);
            tbl.getParts().setObjects(region);
            tbl.setFieldFunctions(new NeoObjectVector(new Object[]{
                    sim.getFieldFunctionManager().getFunction("MachNumber")
            }));
            tbl.extract();
            tbl.export(tmpCsv.getAbsolutePath(), ",");
            sim.getTableManager().removeObjects(Collections.singletonList(tbl));
            List<Double> vals = new ArrayList<>(65536);
            try (BufferedReader br = new BufferedReader(new FileReader(tmpCsv))) {
                br.readLine();
                String line;
                while ((line = br.readLine()) != null) {
                    line = line.trim();
                    if (line.isEmpty()) continue;
                    String[] p = line.split(",");
                    vals.add(Double.parseDouble(p[0].trim()));
                }
            }
            tmpCsv.delete();
            if (vals.isEmpty()) return fallbackMax;
            Collections.sort(vals);
            int idx = Math.min(vals.size() - 1, Math.max(0, (int) Math.floor(q * (vals.size() - 1))));
            return vals.get(idx);
        } catch (Exception ex) {
            sim.println("WARNING: failed to compute Mach quantile, falling back to max: " + ex.getMessage());
            return fallbackMax;
        }
    }

    private static void writeLoadsJson(
            File outFile,
            String caseId, String geomId,
            double alphaDeg, double mach, double reynolds,
            double pInf, double tInf, double rhoInf, double uInf, double muInf, double qInf,
            double sRefFull, double cRef, double xRef, double yRef, double zRef,
            int finalIter, int sweepIters, int maxIters, boolean convergedL1,
            int avgWindowIters, int l1WindowCount, double l1TolCl, double l1TolCd, double l1TolCmy,
            double rangeCl, double rangeCd, double rangeCmy, double stdCl, double stdCd, double stdCmy,
            int surfacePhaseSamples,
            double cl, double cd, double cdP, double cdF, double cmy,
            double clInst, double cdInst, double cdPInst, double cdFInst, double cmyInst,
            double targetYplus, double yPlusMean, double yPlusMax, WallSurfaceStats wallStats,
            double q995Mach, double machMax,
            long volumeCells, int wetWallFaceCount,
            String wallCsvName) {
        String json = String.format(Locale.US,
                "{\n"
                        + "  \"schema\": \"dpanel.sa_rans_case_result.v2\",\n"
                        + "  \"case_id\": \"%s\",\n"
                        + "  \"geom_id\": \"%s\",\n"
                        + "  \"alpha_deg\": %.6f,\n"
                        + "  \"mach\": %.6f,\n"
                        + "  \"reynolds\": %.6e,\n"
                        + "  \"freestream_si\": {\n"
                        + "    \"P_inf_Pa\": %.6f,\n"
                        + "    \"T_inf_K\": %.6f,\n"
                        + "    \"rho_inf\": %.8f,\n"
                        + "    \"U_inf_mps\": %.6f,\n"
                        + "    \"mu_inf_Pas\": %.8e,\n"
                        + "    \"q_inf_Pa\": %.6f\n"
                        + "  },\n"
                        + "  \"reference_full\": {\n"
                        + "    \"ref_area\": %.8f,\n"
                        + "    \"ref_chord\": %.8f,\n"
                        + "    \"ref_point\": [%.8f, %.8f, %.8f],\n"
                        + "    \"half_model\": true,\n"
                        + "    \"symmetry\": true,\n"
                        + "    \"symmetry_factor\": 2.0\n"
                        + "  },\n"
                        + "  \"convergence\": {\n"
                        + "    \"criterion\": \"dpanel_l1_sliding_window_mean_v1\",\n"
                        + "    \"iterations\": %d,\n"
                        + "    \"aoa_sweep_iters\": %d,\n"
                        + "    \"max_iters\": %d,\n"
                        + "    \"avg_window_iters\": %d,\n"
                        + "    \"l1_window_count\": %d,\n"
                        + "    \"converged_l1\": %s,\n"
                        + "    \"converged_cauchy\": %s,\n"
                        + "    \"l1_tol\": {\"CL\": %.6e, \"CD\": %.6e, \"CM_y\": %.6e},\n"
                        + "    \"l1_range\": {\"CL\": %.6e, \"CD\": %.6e, \"CM_y\": %.6e},\n"
                        + "    \"window_std\": {\"CL\": %.6e, \"CD\": %.6e, \"CM_y\": %.6e},\n"
                        + "    \"surface_phase_samples\": %d\n"
                        + "  },\n"
                        + "  \"loads\": {\n"
                        + "    \"CL\": %.8f,\n"
                        + "    \"CD\": %.8f,\n"
                        + "    \"CD_pressure\": %.8f,\n"
                        + "    \"CD_friction\": %.8f,\n"
                        + "    \"CM_y\": %.8f\n"
                        + "  },\n"
                        + "  \"loads_instantaneous_last\": {\n"
                        + "    \"CL\": %.8f,\n"
                        + "    \"CD\": %.8f,\n"
                        + "    \"CD_pressure\": %.8f,\n"
                        + "    \"CD_friction\": %.8f,\n"
                        + "    \"CM_y\": %.8f\n"
                        + "  },\n"
                        + "  \"diagnostics\": {\n"
                        + "    \"target_yplus\": %.2f,\n"
                        + "    \"mean_yplus\": %.5f,\n"
                        + "    \"max_yplus\": %.5f,\n"
                        + "    \"q50_yplus\": %.5f,\n"
                        + "    \"q95_yplus\": %.5f,\n"
                        + "    \"q99_yplus\": %.5f,\n"
                        + "    \"area_frac_lt_1\": %.6f,\n"
                        + "    \"area_frac_1_to_3\": %.6f,\n"
                        + "    \"area_frac_buffer_3_to_30\": %.6f,\n"
                        + "    \"area_frac_gt_30\": %.6f,\n"
                        + "    \"q995_local_mach\": %.6f,\n"
                        + "    \"max_local_mach\": %.6f,\n"
                        + "    \"volume_cell_count\": %d,\n"
                        + "    \"wet_wall_face_count\": %d\n"
                        + "  },\n"
                        + "  \"wall_surface_csv\": \"%s\"\n"
                        + "}\n",
                caseId, geomId, alphaDeg, mach, reynolds,
                pInf, tInf, rhoInf, uInf, muInf, qInf,
                sRefFull, cRef, xRef, yRef, zRef,
                finalIter, sweepIters, maxIters, avgWindowIters, l1WindowCount,
                convergedL1, convergedL1,
                l1TolCl, l1TolCd, l1TolCmy,
                rangeCl, rangeCd, rangeCmy,
                stdCl, stdCd, stdCmy,
                surfacePhaseSamples,
                cl, cd, cdP, cdF, cmy,
                clInst, cdInst, cdPInst, cdFInst, cmyInst,
                targetYplus, yPlusMean, yPlusMax,
                wallStats.q50Yplus, wallStats.q95Yplus, wallStats.q99Yplus,
                wallStats.areaFracLt1, wallStats.areaFrac1To3, wallStats.areaFracBuffer3To30, wallStats.areaFracGt30,
                q995Mach, machMax,
                volumeCells, wetWallFaceCount,
                wallCsvName);
        try (BufferedWriter bw = new BufferedWriter(new FileWriter(outFile))) {
            bw.write(json);
        } catch (IOException e) {
            throw new RuntimeException("Failed writing loads JSON: " + e.getMessage(), e);
        }
    }
}
