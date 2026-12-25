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
import star.common.Dimensions;
import star.common.ExpertInitOption;
import star.common.FieldFunction;
import star.common.FreeStreamBoundary;
import star.common.FvRepresentation;
import star.common.GeometryPart;
import star.common.GridSequencingInit;
import star.common.MonitorIterationStoppingCriterion;
import star.common.MonitorIterationStoppingCriterionAsymptoticType;
import star.common.MonitorIterationStoppingCriterionOption;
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
import star.coupledflow.CoupledEnergyModel;
import star.coupledflow.CoupledFlowModel;
import star.coupledflow.CoupledImplicitSolver;
import star.dualmesher.DualAutoMesher;
import star.energy.ConstantSpecificHeat;
import star.energy.SpecificHeatProperty;
import star.energy.StaticTemperatureProfile;
import star.energy.SutherlandLaw;
import star.energy.WallThermalOption;
import star.flow.DynamicViscosityProperty;
import star.flow.ForceCoefficientReport;
import star.flow.ForceReportForceOption;
import star.flow.IdealGasModel;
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
import star.meshing.PartsWakeRefinementValuesManager;
import star.meshing.SimpleBlockPart;
import star.meshing.SimpleSpherePart;
import star.meshing.SubtractPartsOperation;
import star.meshing.SurfaceCurvature;
import star.meshing.SurfaceCustomMeshControl;
import star.prismmesher.CustomPrismValuesManager;
import star.prismmesher.NumPrismLayers;
import star.prismmesher.PartsCustomPrismsOption;
import star.prismmesher.PartsCustomizePrismMesh;
import star.prismmesher.PrismLayerStretching;
import star.prismmesher.PrismThickness;
import star.resurfacer.ResurfacerAutoMesher;
import star.resurfacer.ResurfacerElementTypeOption;
import star.resurfacer.SurfaceGrowthRate;
import star.saturb.SaAllYplusWallTreatment;
import star.saturb.SaTurbCurvatureCorrectionOption;
import star.saturb.SaTurbModel;
import star.saturb.SpalartAllmarasTurbulence;
import star.turbulence.RansTurbulenceModel;
import star.turbulence.TurbulentModel;
import star.vis.CurrentView;
import star.vis.PartDisplayer;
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
        final double targetYplus = dblProp("case.target_yplus", 30.0);
        final double yPlus1Centroid = dblProp("case.y_plus1_centroid", 5.0e-6);
        final double prismFirstLayer = dblProp("case.prism_first_layer", 2.0 * targetYplus * yPlus1Centroid);
        final double farfieldMult = dblProp("case.farfield_mult", 30.0);
        final int maxIters = intProp("case.max_iters", 1800);
        final int numPrismLayers = intProp("case.prism_layers", 13);
        final double prismStretch = dblProp("case.prism_stretch", 1.25);
        final long maxVolumeCells = longProp("case.max_cells", 3000000L);
        final double cauchyTolCl = dblProp("case.cauchy_tol_cl", 5.0e-4);
        final double cauchyTolCd = dblProp("case.cauchy_tol_cd", 5.0e-5);
        final int cauchySamples = intProp("case.cauchy_samples", 120);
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
        double baseSize = Math.max(0.16 * lenScale, 1.0e-3);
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

            // 5. Automated Mesh: Quad-Dominant Resurfacer + Parallel Mode + Polyhedral + y+~30 Prism Layers
            AutoMeshOperation autoMesh = sim.get(MeshOperationManager.class).createAutoMeshOperation(
                    Arrays.asList(
                            "star.resurfacer.ResurfacerAutoMesher",
                            "star.dualmesher.DualAutoMesher",
                            "star.prismmesher.PrismAutoMesher"
                    ),
                    new NeoObjectVector(new Object[]{fluidPart}));
            autoMesh.setPresentationName("Auto_Poly_QuadDom_Parallel_y30");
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
                }
            }

            autoMesh.getDefaultValues().get(BaseSize.class).setValue(baseSize);

            SurfaceCurvature surfCurv = autoMesh.getDefaultValues().get(SurfaceCurvature.class);
            surfCurv.setNumPointsAroundCircle(54.0);

            SurfaceGrowthRate surfGrowth = autoMesh.getDefaultValues().get(SurfaceGrowthRate.class);
            surfGrowth.setGrowthRateOption(SurfaceGrowthRate.GrowthRateOption.USER_SPECIFIED);
            surfGrowth.setGrowthRate(1.25);

            autoMesh.getDefaultValues().get(NumPrismLayers.class).getNumLayersValue().getQuantity().setValue(numPrismLayers);
            autoMesh.getDefaultValues().get(PrismLayerStretching.class).getStretchingQuantity().setValue(prismStretch);
            PrismThickness globalPrismThick = autoMesh.getDefaultValues().get(PrismThickness.class);
            globalPrismThick.getRelativeOrAbsoluteOption().setToAbsolute();
            globalPrismThick.getAbsoluteSizeValue().setValueAndUnits(totalPrismThick, mUnit);

            SurfaceCustomMeshControl wallCtrl = autoMesh.getCustomMeshControls().createSurfaceControl();
            wallCtrl.setPresentationName("Airframe_Wall_Refinement");
            wallCtrl.getGeometryObjects().setObjects(wallBnd.getPartSurfaceGroup().getObjects());
            wallCtrl.getCustomConditions().get(PartsTargetSurfaceSizeOption.class)
                    .setSelected(PartsTargetSurfaceSizeOption.Type.CUSTOM);
            wallCtrl.getCustomConditions().get(PartsMinimumSurfaceSizeOption.class)
                    .setSelected(PartsMinimumSurfaceSizeOption.Type.CUSTOM);
            wallCtrl.getCustomValues().get(PartsTargetSurfaceSize.class)
                    .getRelativeSizeScalar().setValue(0.055 * lenScale / baseSize * 100.0);
            wallCtrl.getCustomValues().get(PartsMinimumSurfaceSize.class)
                    .getRelativeSizeScalar().setValue(0.0075 * cRef / baseSize * 100.0);
            // Airframe_Wall uses the exact global y+~30 prism defaults configured above;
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
                    .getRelativeSizeScalar().setValue(0.12 * rFar / baseSize * 100.0);
            farCtrl.getCustomValues().get(PartsMinimumSurfaceSize.class)
                    .getRelativeSizeScalar().setValue(0.05 * lenScale / baseSize * 100.0);
            farCtrl.getCustomConditions().get(PartsCustomizePrismMesh.class)
                    .getCustomPrismOptions().setSelected(PartsCustomPrismsOption.Type.DISABLE);

            double midAlphaRad = Math.toRadians(0.5 * (alphasDeg[0] + alphasDeg[alphasDeg.length - 1]));
            double wakeSize = 0.12 * lenScale;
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
                wakeVals.getDistance().setValueAndUnits(3.5 * cRef, mUnit);
                wakeVals.getSpreadAngle().setValue(Math.toRadians(12.0));
                wakeVals.getRelativeOrAbsoluteOption().setToAbsolute();
                wakeVals.getAbsoluteRefSize().getValue().setValueAndUnits(wakeSize, mUnit);
            } else {
                sim.println("INFO: PartsWakeRefinementValuesManager unavailable on surface control; wake refinement skipped cleanly.");
            }

            sim.println(String.format(
                    "Meshing (QuadDom+Parallel+Poly): R_far=%.3f m, lenScale=%.4f m, base=%.4f m, h1=%.3e m (y+~%.0f), layers=%d, tot_prism=%.4f m",
                    rFar, lenScale, baseSize, prismFirstLayer, targetYplus, numPrismLayers, totalPrismThick));
            autoMesh.execute();

            FvRepresentation fvRep = (FvRepresentation) sim.getRepresentationManager().getDefaultFvRepresentation();
            volumeCells = fvRep.getCellCount();
            sim.println(String.format("Initial volume cell count: %d (cap=%d)", volumeCells, maxVolumeCells));
            if (volumeCells > maxVolumeCells) {
                double scaleUp = Math.pow((double) volumeCells / (0.80 * (double) maxVolumeCells), 1.0 / 3.0);
                baseSize *= scaleUp;
                wakeSize *= scaleUp;
                autoMesh.getDefaultValues().get(BaseSize.class).setValue(baseSize);
                if (wakeVals != null) {
                    wakeVals.getAbsoluteRefSize().getValue().setValueAndUnits(wakeSize, mUnit);
                }
                wallCtrl.getCustomValues().get(PartsTargetSurfaceSize.class)
                        .getRelativeSizeScalar().setValue(0.055 * lenScale * scaleUp / baseSize * 100.0);
                farCtrl.getCustomValues().get(PartsTargetSurfaceSize.class)
                        .getRelativeSizeScalar().setValue(0.12 * rFar / baseSize * 100.0);
                sim.println(String.format("Cell count exceeded cap; coarsening by %.3fx (new base=%.4f m) and re-meshing ...", scaleUp, baseSize));
                autoMesh.execute();
                volumeCells = fvRep.getCellCount();
                sim.println(String.format("Post-coarsen volume cell count: %d", volumeCells));
                if (volumeCells > maxVolumeCells) {
                    throw new RuntimeException("Volume cell count still exceeds cap: " + volumeCells + " > " + maxVolumeCells);
                }
            }

            double symTolY = 1.0e-5 * Math.max(cRef, 1.0e-3);
            double meanAbsNy = verifySymmetryBoundaryNormals(sim, symBnd, symTolY);
            double hemiRelErr = verifyHemisphereFreestreamArea(sim, fsBnd, rFar);
            double wetWallAreaHalfM2 = verifyWetWallPhysicalArea(sim, wallBnd, sRefFull);
            double meshSec = (System.nanoTime() - tMeshStart) * 1.0e-9;

            if (meshOnly) {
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
                        rFar, lenScale, baseSize,
                        targetYplus, prismFirstLayer, numPrismLayers, prismStretch, totalPrismThick,
                        meanAbsNy, hemiRelErr, meshSec);

                if (saveMeshSim) {
                    File meshSim = new File(meshDir, geomId + "_meshed.sim");
                    sim.saveState(meshSim.getAbsolutePath());
                }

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
                } catch (Throwable vizEx) {
                    sim.println("WARN mesh PNG scene export skipped: " + vizEx.getMessage());
                }

                sim.println(String.format(
                        "=== MESH_ONLY DONE %s: cells=%d, interior=%d, wallFaces=%d, symFaces=%d, fsFaces=%d, mean|ny|=%.6f, hemiErr=%.4f, sec=%.1f ===",
                        geomId, volumeCells, interiorFaces, wetWallFaces, symFaces, fsFaces, meanAbsNy, hemiRelErr, meshSec));
                return;
            }
        }

        // 7. Physics Continuum: Coupled Ideal-Gas Flow + Sutherland + SA-RC + All-y+
        PhysicsContinuum phys = sim.getContinuumManager().createContinuum(PhysicsContinuum.class);
        phys.setPresentationName("Air_IdealGas_SARC");
        phys.enable(SteadyModel.class);
        phys.enable(SingleComponentGasModel.class);
        phys.enable(IdealGasModel.class);
        phys.enable(CoupledFlowModel.class);
        phys.enable(CoupledEnergyModel.class);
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
        phys.getReferenceValues().get(ReferencePressure.class).setValue(0.0);

        star.flow.MachNumberProfile fsMach = fsBnd.getValues().get(star.flow.MachNumberProfile.class);
        fsMach.getMethod(star.common.ConstantScalarProfileMethod.class).getQuantity().setValue(mach);
        StaticTemperatureProfile fsTemp = fsBnd.getValues().get(StaticTemperatureProfile.class);
        fsTemp.getMethod(star.common.ConstantScalarProfileMethod.class).getQuantity().setValue(tInf);
        star.flow.StaticPressureProfile fsPres = fsBnd.getValues().get(star.flow.StaticPressureProfile.class);
        fsPres.getMethod(star.common.ConstantScalarProfileMethod.class).getQuantity().setValue(pInf);
        star.flow.FlowDirectionProfile fsDir = fsBnd.getValues().get(star.flow.FlowDirectionProfile.class);
        wallBnd.getConditions().get(WallThermalOption.class).setSelected(WallThermalOption.Type.ADIABATIC);

        // 8. Field functions normalized by q_inf
        UserFieldFunction cpFF = sim.getFieldFunctionManager().createFieldFunction();
        cpFF.setFunctionName("DPanel_Cp");
        cpFF.setPresentationName("DPanel_Cp");
        cpFF.setDefinition(String.format("(${Pressure} - %.12e) / %.12e", pInf, qInf));

        UserFieldFunction cfxFF = sim.getFieldFunctionManager().createFieldFunction();
        cfxFF.setFunctionName("DPanel_Cf_x");
        cfxFF.setPresentationName("DPanel_Cf_x");
        cfxFF.setDefinition(String.format("$$WallShearStress[0] / %.12e", qInf));

        UserFieldFunction cfyFF = sim.getFieldFunctionManager().createFieldFunction();
        cfyFF.setFunctionName("DPanel_Cf_y");
        cfyFF.setPresentationName("DPanel_Cf_y");
        cfyFF.setDefinition(String.format("$$WallShearStress[1] / %.12e", qInf));

        UserFieldFunction cfzFF = sim.getFieldFunctionManager().createFieldFunction();
        cfzFF.setFunctionName("DPanel_Cf_z");
        cfzFF.setPresentationName("DPanel_Cf_z");
        cfzFF.setDefinition(String.format("$$WallShearStress[2] / %.12e", qInf));

        // 9. Force & Moment reports (S_ref_half = S_ref_full / 2.0 -> exact full-aircraft coefficients)
        final double sRefHalfForReport = sRefFull / SYMMETRY_FACTOR;
        ForceCoefficientReport clRep = createForceCoeffReport(
                sim, "CL_Full", wallBnd, new double[]{0.0, 0.0, 1.0}, rhoInf, uInf, sRefHalfForReport, pInf, ForceReportForceOption.Type.PRESSURE_AND_SHEAR);
        ForceCoefficientReport cdRep = createForceCoeffReport(
                sim, "CD_Full", wallBnd, new double[]{1.0, 0.0, 0.0}, rhoInf, uInf, sRefHalfForReport, pInf, ForceReportForceOption.Type.PRESSURE_AND_SHEAR);
        ForceCoefficientReport cdPRep = createForceCoeffReport(
                sim, "CD_Pressure_Full", wallBnd, new double[]{1.0, 0.0, 0.0}, rhoInf, uInf, sRefHalfForReport, pInf, ForceReportForceOption.Type.PRESSURE);
        ForceCoefficientReport cdFRep = createForceCoeffReport(
                sim, "CD_Friction_Full", wallBnd, new double[]{1.0, 0.0, 0.0}, rhoInf, uInf, sRefHalfForReport, pInf, ForceReportForceOption.Type.SHEAR);

        MomentCoefficientReport cmyRep = sim.getReportManager().createReport(MomentCoefficientReport.class);
        cmyRep.setPresentationName("CMy_Full");
        cmyRep.getParts().setObjects(wallBnd);
        cmyRep.getDirection().setComponents(0.0, 1.0, 0.0);
        cmyRep.getOrigin().setComponentsAndUnits(xRef, yRef, zRef, mUnit);
        cmyRep.getReferenceDensity().setValue(rhoInf);
        cmyRep.getReferenceVelocity().setValue(uInf);
        cmyRep.getReferenceArea().setValue(sRefHalfForReport);
        cmyRep.getReferenceRadius().setValue(cRef);
        cmyRep.getReferencePressure().setValue(pInf);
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

        CoupledImplicitSolver solver = sim.getSolverManager().getSolver(CoupledImplicitSolver.class);
        solver.setCFL(5.0);
        StepStoppingCriterion stepStop =
                (StepStoppingCriterion) sim.getSolverStoppingCriterionManager().getSolverStoppingCriterion("Maximum Steps");

        // 10. Solve AoA sequence with Grid Sequencing Init on k=0 and warm-start continuation on k>=1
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
                phys.getInitialConditions().get(star.flow.StaticPressureProfile.class)
                        .getMethod(star.common.ConstantScalarProfileMethod.class).getQuantity().setValue(pInf);
                solver.getExpertInitManager().getExpertInitOption().setSelected(ExpertInitOption.Type.GRID_SEQ_METHOD);
                GridSequencingInit gsi = (GridSequencingInit) solver.getExpertInitManager().getInit();
                gsi.setMaxGSLevels(4);
            } else {
                solver.getExpertInitManager().getExpertInitOption().setSelected(ExpertInitOption.Type.NO_METHOD);
            }

            // Fresh per-AoA Cauchy monitors so previous AoA history never pollutes stopping window
            ReportMonitor clMon = clRep.createMonitor();
            clMon.setPresentationName("CL_Mon_k" + k);
            ReportMonitor cdMon = cdRep.createMonitor();
            cdMon.setPresentationName("CD_Mon_k" + k);

            MonitorIterationStoppingCriterion clStop = clMon.createIterationStoppingCriterion();
            clStop.setPresentationName("CL_Asym_k" + k);
            clStop.getCriterionOption().setSelected(MonitorIterationStoppingCriterionOption.Type.ASYMPTOTIC);
            MonitorIterationStoppingCriterionAsymptoticType clAsym =
                    (MonitorIterationStoppingCriterionAsymptoticType) clStop.getCriterionType();
            clAsym.getMaxWidth().setValue(cauchyTolCl);
            clAsym.setNumberSamples(cauchySamples);

            MonitorIterationStoppingCriterion cdStop = cdMon.createIterationStoppingCriterion();
            cdStop.setPresentationName("CD_Asym_k" + k);
            cdStop.getCriterionOption().setSelected(MonitorIterationStoppingCriterionOption.Type.ASYMPTOTIC);
            MonitorIterationStoppingCriterionAsymptoticType cdAsym =
                    (MonitorIterationStoppingCriterionAsymptoticType) cdStop.getCriterionType();
            cdAsym.getMaxWidth().setValue(cauchyTolCd);
            cdAsym.setNumberSamples(cauchySamples);

            int startIter = sim.getSimulationIterator().getCurrentIteration();
            int targetEndIter = startIter + maxIters;
            stepStop.setMaximumNumberSteps(targetEndIter);

            sim.println(String.format("=== SOLVE [%d/%d] %s: alpha=%.2f deg (startIter=%d, budget=%d) ===",
                    k + 1, caseIds.length, cid, alphaDeg, startIter, maxIters));

            int warmupSteps = Math.min(maxIters, cauchySamples);
            if (warmupSteps > 0) {
                sim.getSimulationIterator().step(warmupSteps);
            }
            if (sim.getSimulationIterator().getCurrentIteration() < targetEndIter
                    && !(clStop.getIsSatisfied() && cdStop.getIsSatisfied())) {
                sim.getSimulationIterator().run();
            }

            int finalIter = sim.getSimulationIterator().getCurrentIteration();
            int sweepIters = finalIter - startIter;
            boolean clConv = clStop.getIsSatisfied();
            boolean cdConv = cdStop.getIsSatisfied();
            boolean convergedCauchy = clConv && cdConv;

            double clVal = clRep.getReportMonitorValue();
            double cdVal = cdRep.getReportMonitorValue();
            double cdPVal = cdPRep.getReportMonitorValue();
            double cdFVal = cdFRep.getReportMonitorValue();
            double cmyVal = cmyRep.getReportMonitorValue();
            double yPlusMean = yPlusMeanRep.getReportMonitorValue();
            double yPlusMax = yPlusMaxRep.getReportMonitorValue();
            double machMax = machMaxRep.getReportMonitorValue();

            File rawTableCsv = new File(outDir, cid + "_wall_raw.csv");
            File outWallCsv = new File(outDir, cid + "_wall_surface.csv");
            int wetWallFaceCount = exportWetWallSurfaceCsv(sim, wallBnd, cpFF, cfxFF, cfyFF, cfzFF, rawTableCsv, outWallCsv);
            double q995Mach = computeVolumeMachQuantile(sim, region, outDir, cid, 0.995, machMax);

            File loadsJson = new File(outDir, cid + "_loads.json");
            writeLoadsJson(loadsJson, cid, geomId, alphaDeg, mach, reynolds,
                    pInf, tInf, rhoInf, uInf, muInf, qInf,
                    sRefFull, cRef, xRef, yRef, zRef,
                    finalIter, sweepIters, maxIters, convergedCauchy, clConv, cdConv,
                    clVal, cdVal, cdPVal, cdFVal, cmyVal,
                    targetYplus, yPlusMean, yPlusMax, q995Mach, machMax,
                    volumeCells, wetWallFaceCount,
                    outWallCsv.getName());

            sim.println(String.format(
                    "=== DONE %s: sweep_iters=%d, cauchy=%s, CL=%.5f, CD=%.5f (p=%.5f, f=%.5f), CMy=%.5f, y+mean=%.2f, q995M=%.4f, cells=%d, wallFaces=%d ===",
                    cid, sweepIters, convergedCauchy, clVal, cdVal, cdPVal, cdFVal, cmyVal, yPlusMean, q995Mach, volumeCells, wetWallFaceCount));

            // Remove temporary per-AoA stopping criteria and monitors before next angle
            sim.getSolverStoppingCriterionManager().removeObjects(Arrays.asList(clStop, cdStop));
            sim.getMonitorManager().removeObjects(Arrays.asList(clMon, cdMon));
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
                        + "  \"schema\": \"dpanel.sa_rans_mesh_audit.v1\",\n"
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
                rFar, lenScale, baseSize,
                targetYplus, prismFirstLayer, prismLayers, prismStretch, prismTotalThick,
                symMeanAbsNy, hemiRelErr, meshSec);
        try (BufferedWriter bw = new BufferedWriter(new FileWriter(outFile))) {
            bw.write(json);
        } catch (IOException e) {
            throw new RuntimeException("Failed writing mesh audit JSON: " + e.getMessage(), e);
        }
    }

    private static int exportWetWallSurfaceCsv(
            Simulation sim,
            Boundary wallBnd,
            FieldFunction cpFF,
            FieldFunction cfxFF,
            FieldFunction cfyFF,
            FieldFunction cfzFF,
            File rawCsv,
            File cleanCsv) {
        XyzInternalTable tbl = sim.getTableManager().createTable(XyzInternalTable.class);
        tbl.setPresentationName("WetWall_Export_" + cleanCsv.getName());
        tbl.getParts().setObjects(wallBnd);

        FieldFunction areaVec = sim.getFieldFunctionManager().getFunction("Area");
        FieldFunction posFn = sim.getFieldFunctionManager().getFunction("Position");
        tbl.setFieldFunctions(new NeoObjectVector(new Object[]{
                posFn.getComponentFunction(0),
                posFn.getComponentFunction(1),
                posFn.getComponentFunction(2),
                areaVec.getComponentFunction(0),
                areaVec.getComponentFunction(1),
                areaVec.getComponentFunction(2),
                cpFF, cfxFF, cfyFF, cfzFF
        }));
        tbl.extract();
        tbl.export(rawCsv.getAbsolutePath(), ",");

        int count = 0;
        try (BufferedReader br = new BufferedReader(new FileReader(rawCsv));
             BufferedWriter bw = new BufferedWriter(new FileWriter(cleanCsv))) {
            String header = br.readLine();
            if (header == null) {
                throw new RuntimeException("Empty raw wall surface export: " + rawCsv);
            }
            bw.write("x,y,z,area,nx,ny,nz,Cp,Cf_x,Cf_y,Cf_z\n");
            String line;
            while ((line = br.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty()) continue;
                String[] parts = line.split(",");
                if (parts.length < 10) continue;
                double x = Double.parseDouble(parts[0].trim());
                double y = Double.parseDouble(parts[1].trim());
                double z = Double.parseDouble(parts[2].trim());
                double ax = Double.parseDouble(parts[3].trim());
                double ay = Double.parseDouble(parts[4].trim());
                double az = Double.parseDouble(parts[5].trim());
                double area = Math.sqrt(ax * ax + ay * ay + az * az);
                if (area <= 1.0e-18) continue;
                double nx = ax / area;
                double ny = ay / area;
                double nz = az / area;
                double cp = Double.parseDouble(parts[6].trim());
                double cfx = Double.parseDouble(parts[7].trim());
                double cfy = Double.parseDouble(parts[8].trim());
                double cfz = Double.parseDouble(parts[9].trim());
                bw.write(String.format(Locale.US,
                        "%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e,%.10e\n",
                        x, y, z, area, nx, ny, nz, cp, cfx, cfy, cfz));
                count++;
            }
            if (count == 0) {
                throw new RuntimeException("Zero wet-wall faces exported to " + cleanCsv);
            }
        } catch (IOException e) {
            throw new RuntimeException("Failed converting wall surface CSV: " + e.getMessage(), e);
        }
        rawCsv.delete();
        return count;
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
            int finalIter, int sweepIters, int maxIters, boolean convergedCauchy, boolean clConv, boolean cdConv,
            double cl, double cd, double cdP, double cdF, double cmy,
            double targetYplus, double yPlusMean, double yPlusMax, double q995Mach, double machMax,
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
                        + "    \"iterations\": %d,\n"
                        + "    \"aoa_sweep_iters\": %d,\n"
                        + "    \"max_iters\": %d,\n"
                        + "    \"converged_cauchy\": %s,\n"
                        + "    \"cl_asymptotic_satisfied\": %s,\n"
                        + "    \"cd_asymptotic_satisfied\": %s\n"
                        + "  },\n"
                        + "  \"loads\": {\n"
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
                finalIter, sweepIters, maxIters, convergedCauchy, clConv, cdConv,
                cl, cd, cdP, cdF, cmy,
                targetYplus, yPlusMean, yPlusMax, q995Mach, machMax,
                volumeCells, wetWallFaceCount,
                wallCsvName);
        try (BufferedWriter bw = new BufferedWriter(new FileWriter(outFile))) {
            bw.write(json);
        } catch (IOException e) {
            throw new RuntimeException("Failed writing loads JSON: " + e.getMessage(), e);
        }
    }
}
