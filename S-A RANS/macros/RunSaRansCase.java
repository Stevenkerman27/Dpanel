// Parametric STAR-CCM+ batch macro for DPanel multi-wing pure-airframe S-A RANS.
//
// Invocation:
//   starccm+ -batch "macros/RunSaRansCase.java" -np <cores> -power \
//     -Dcase.id=<case_id> \
//     -Dcase.geom_id=<geom_id> \
//     -Dcase.step_path=/abs/path/<geom_id>.step \
//     -Dcase.out_dir=/abs/path/results/<case_id> \
//     -Dcase.alpha_deg=4.0 \
//     -Dcase.mach=0.35 \
//     -Dcase.reynolds=4.5e6 \
//     -Dcase.p_inf=101325.0 \
//     -Dcase.t_inf=288.15 \
//     -Dcase.rho_inf=1.225 \
//     -Dcase.u_inf=119.1 \
//     -Dcase.mu_inf=1.789e-5 \
//     -Dcase.q_inf=8688.0 \
//     -Dcase.s_ref=2.5 \
//     -Dcase.c_ref=0.8 \
//     -Dcase.x_ref=0.5 -Dcase.y_ref=0.0 -Dcase.z_ref=0.0 \
//     -Dcase.y_plus1_centroid=3.5e-6 \
//     -Dcase.prism_first_layer=7.0e-6 \
//     -Dcase.max_iters=2500 \
//     -Dcase.farfield_mult=40.0 \
//     -Dcase.save_sim=false
//
// Symmetry convention (strict DPanel global rule):
//   - Positive-y half-model (y >= 0).
//   - y = 0 cut plane is tagged as Symmetry (NOT a wet wall).
//   - Full-aircraft loads: CL/CD = 2.0 * F_half / (q_inf * S_ref_full),
//                          CM_y  = 2.0 * M_y_half / (q_inf * S_ref_full * c_ref_full).
//   - Surface CSV exports wet-wall faces ONLY (Airframe_Wall boundary):
//       x, y, z, area, nx, ny, nz, Cp, Cf_x, Cf_y, Cf_z
//
// Compatible with Simcenter STAR-CCM+ 2306–2502 Java API (compile-check on target host).

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

import star.base.neo.DoubleVector;
import star.base.neo.NeoObjectVector;
import star.base.report.AreaAverageReport;
import star.base.report.MaxReport;
import star.base.report.ReportMonitor;
import star.common.Boundary;
import star.common.FieldFunction;
import star.common.FreestreamBoundary;
import star.common.GeometryPart;
import star.common.MonitorIterationStoppingCriterion;
import star.common.MonitorIterationStoppingCriterionAsymptoticType;
import star.common.MonitorIterationStoppingCriterionOption;
import star.common.PartImportManager;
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
import star.coupledflow.GridSequencingInit;
import star.energy.AdiabaticOption;
import star.energy.WallThermalOption;
import star.flow.ForceCoefficientReport;
import star.flow.ForceOption;
import star.flow.MomentCoefficientReport;
import star.material.ConstantSpecificHeat;
import star.material.Gas;
import star.material.IdealGasModel;
import star.material.SingleComponentGasModel;
import star.material.SutherlandLaw;
import star.meshing.AutoMeshOperation;
import star.meshing.CadPart;
import star.meshing.GenericAbsoluteSize;
import star.meshing.IntersectPartsOperation;
import star.meshing.MeshOperationManager;
import star.meshing.MeshOperationPart;
import star.meshing.MeshPartFactory;
import star.meshing.PartsMinimumSurfaceSize;
import star.meshing.PartsTargetSurfaceSize;
import star.meshing.PartsWakeRefinementOption;
import star.meshing.SimpleBlockPart;
import star.meshing.SimpleSpherePart;
import star.meshing.SubtractPartsOperation;
import star.meshing.SurfaceCurvature;
import star.meshing.SurfaceCustomMeshControl;
import star.meshing.WakeRefinementSet;
import star.prismmesher.CustomPrismValuesManager;
import star.prismmesher.NumPrismLayers;
import star.prismmesher.PartsCustomPrismsOption;
import star.prismmesher.PartsCustomizePrismMesh;
import star.prismmesher.PrismLayerStretching;
import star.prismmesher.PrismThickness;
import star.sa.AllYplusWallTreatment;
import star.sa.SARCModel;
import star.sa.SpalartAllmarasModel;
import star.sa.SpalartAllmarasTurbModel;
import star.turbulence.RansTurbulenceModel;
import star.turbulence.TurbulentModel;

public class RunSaRansCase extends StarMacro {

    private static final double SYMMETRY_FACTOR = 2.0;

    private static String reqProp(String key) {
        String val = System.getProperty(key);
        if (val == null || val.trim().isEmpty()) {
            throw new IllegalArgumentException("Missing required Java property -D" + key);
        }
        return val.trim();
    }

    private static double dblProp(String key, double defVal) {
        String val = System.getProperty(key);
        if (val == null || val.trim().isEmpty()) {
            return defVal;
        }
        return Double.parseDouble(val.trim());
    }

    private static int intProp(String key, int defVal) {
        String val = System.getProperty(key);
        if (val == null || val.trim().isEmpty()) {
            return defVal;
        }
        return Integer.parseInt(val.trim());
    }

    private static boolean boolProp(String key, boolean defVal) {
        String val = System.getProperty(key);
        if (val == null || val.trim().isEmpty()) {
            return defVal;
        }
        return Boolean.parseBoolean(val.trim());
    }

    @Override
    public void execute() {
        Locale.setDefault(Locale.US);
        Simulation sim = getActiveSimulation();

        // 1. Read parametric case configuration from -Dcase.* properties
        final String caseId = reqProp("case.id");
        final String geomId = reqProp("case.geom_id");
        final String stepPath = reqProp("case.step_path");
        final String outDirStr = reqProp("case.out_dir");
        final double alphaDeg = dblProp("case.alpha_deg", 0.0);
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
        final double yPlus1Centroid = dblProp("case.y_plus1_centroid", 5.0e-6);
        final double prismFirstLayer = dblProp("case.prism_first_layer", 2.0 * yPlus1Centroid);
        final double farfieldMult = dblProp("case.farfield_mult", 40.0);
        final int maxIters = intProp("case.max_iters", 2500);
        final int numPrismLayers = intProp("case.prism_layers", 32);
        final double prismStretch = dblProp("case.prism_stretch", 1.18);
        final double cauchyTolCl = dblProp("case.cauchy_tol_cl", 5.0e-4);
        final double cauchyTolCd = dblProp("case.cauchy_tol_cd", 5.0e-5);
        final int cauchySamples = intProp("case.cauchy_samples", 150);
        final boolean saveSim = boolProp("case.save_sim", false);

        final File outDir = new File(outDirStr);
        if (!outDir.exists() && !outDir.mkdirs()) {
            throw new RuntimeException("Failed to create output directory: " + outDirStr);
        }

        final double alphaRad = Math.toRadians(alphaDeg);
        final double cosA = Math.cos(alphaRad);
        final double sinA = Math.sin(alphaRad);
        final double[] flowDir = new double[]{cosA, 0.0, sinA};
        final double[] dragDir = new double[]{cosA, 0.0, sinA};
        final double[] liftDir = new double[]{-sinA, 0.0, cosA};

        Units mUnit = sim.getUnitsManager().getPreferredUnits(
                sim.getUnitsManager().getUnits("m"));

        sim.println("=== DPanel S-A RANS Case: " + caseId + " (geom=" + geomId + ") ===");
        sim.println(String.format(
                "alpha=%.2f deg, M=%.4f, Re=%.3e, P_inf=%.2f Pa, T_inf=%.2f K, rho=%.5f, U=%.3f m/s, q=%.2f Pa",
                alphaDeg, mach, reynolds, pInf, tInf, rhoInf, uInf, qInf));

        // 2. Import y >= 0 airframe half-solid STEP
        PartImportManager pim = sim.get(PartImportManager.class);
        pim.importCadPart(stepPath, "SharpEdges", 30.0, 2, true, 1.0E-5, true, false, false, false);

        Collection<GeometryPart> importedParts = new ArrayList<>();
        for (GeometryPart p : sim.getGeometryPartManager().getParts()) {
            if (p.getPresentationName().contains(geomId) || p instanceof CadPart) {
                importedParts.add(p);
            }
        }
        if (importedParts.isEmpty()) {
            throw new RuntimeException("No CAD parts imported from STEP: " + stepPath);
        }

        // Compute airframe bounding box center from imported part extents
        double[] extMin = new double[]{Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY};
        double[] extMax = new double[]{Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY};
        for (GeometryPart p : importedParts) {
            double[] bb = p.getBoundingBox();
            // [xmin, ymin, zmin, xmax, ymax, zmax]
            for (int k = 0; k < 3; k++) {
                extMin[k] = Math.min(extMin[k], bb[k]);
                extMax[k] = Math.max(extMax[k], bb[k + 3]);
            }
        }
        double cx = 0.5 * (extMin[0] + extMax[0]);
        double cz = 0.5 * (extMin[2] + extMax[2]);
        double rFar = Math.max(farfieldMult * cRef, 15.0 * (extMax[0] - extMin[0]));

        // 3. Build positive-y hemispherical/bullet farfield (R = 40 * c_ref) via Sphere + half-space box
        MeshPartFactory mpf = sim.get(MeshPartFactory.class);
        SimpleSpherePart ffSphere = mpf.createNewSpherePart(sim.getGeometryPartManager());
        ffSphere.setPresentationName("Farfield_Sphere");
        ffSphere.getOrigin().setCoordinate(mUnit, mUnit, mUnit, new DoubleVector(new double[]{cx, 0.0, cz}));
        ffSphere.getRadius().setValueAndUnits(rFar, mUnit);

        // Clip sphere strictly to y >= 0 using a large block
        SimpleBlockPart posYBlock = mpf.createNewBlockPart(sim.getGeometryPartManager());
        posYBlock.setPresentationName("PosY_HalfSpace");
        posYBlock.getCorner1().setCoordinate(mUnit, mUnit, mUnit,
                new DoubleVector(new double[]{cx - 1.2 * rFar, 0.0, cz - 1.2 * rFar}));
        posYBlock.getCorner2().setCoordinate(mUnit, mUnit, mUnit,
                new DoubleVector(new double[]{cx + 1.2 * rFar, 1.2 * rFar, cz + 1.2 * rFar}));

        // Intersect sphere with y >= 0 half-space
        Set<GeometryPart> partsBeforeInt = new HashSet<>(sim.getGeometryPartManager().getParts());
        IntersectPartsOperation intersectOp =
                (IntersectPartsOperation) sim.get(MeshOperationManager.class)
                        .createIntersectPartsOperation(new NeoObjectVector(new Object[]{ffSphere, posYBlock}));
        intersectOp.setPresentationName("Farfield_HalfDome");
        intersectOp.setPerformCADBoolean(true);
        intersectOp.execute();
        GeometryPart farfieldHalf = findNewPart(sim, partsBeforeInt, "Farfield_Dome_PosY");
        farfieldHalf.setPresentationName("Farfield_Dome_PosY");

        // Subtract airframe half-solid from farfield half-dome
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

        // 4. Create Region and auto-tag surfaces: Symmetry (y=0), Freestream (outer dome), Airframe_Wall (OML)
        Region region = sim.getRegionManager().createEmptyRegion();
        region.setPresentationName("Fluid");
        sim.getRegionManager().newRegionsFromParts(
                new NeoObjectVector(new Object[]{fluidPart}), "OneRegionPerPart",
                region, "OneBoundaryPerPartSurface", null, "OneFeatureCurve", null, true);

        Boundary symBnd = region.getBoundaryManager().createEmptyBoundary();
        symBnd.setPresentationName("Symmetry");
        symBnd.setBoundaryType(SymmetryBoundary.class);

        Boundary fsBnd = region.getBoundaryManager().createEmptyBoundary();
        fsBnd.setPresentationName("Freestream");
        fsBnd.setBoundaryType(FreestreamBoundary.class);

        Boundary wallBnd = region.getBoundaryManager().createEmptyBoundary();
        wallBnd.setPresentationName("Airframe_Wall");
        wallBnd.setBoundaryType(WallBoundary.class);

        final double symTolY = 1.0e-5 * Math.max(cRef, 1.0e-3);
        final double outerDist = 0.85 * rFar;

        List<Boundary> existingBnds = new ArrayList<>(region.getBoundaryManager().getBoundaries());
        for (Boundary b : existingBnds) {
            String bn = b.getPresentationName();
            if (bn.equals("Symmetry") || bn.equals("Freestream") || bn.equals("Airframe_Wall")) {
                continue;
            }
            Collection<PartSurface> pSurfs = b.getPartSurfaceGroup().getObjects();
            for (PartSurface ps : new ArrayList<>(pSurfs)) {
                double[] bb = ps.getBoundingBox();
                double ymin = bb[1], ymax = bb[4];
                double ySpan = ymax - ymin;
                double dxMax = Math.max(Math.abs(bb[0] - cx), Math.abs(bb[3] - cx));
                double dyMax = Math.max(Math.abs(bb[1]), Math.abs(bb[4]));
                double dzMax = Math.max(Math.abs(bb[2] - cz), Math.abs(bb[5] - cz));
                double rMax = Math.sqrt(dxMax * dxMax + dyMax * dyMax + dzMax * dzMax);

                // Strict y=0 analytical symmetry plane check (|y| < 1e-5 * c_ref, flat in y)
                // Combined with mesh-level normal verification |n_y| > 0.999 post-mesh below.
                if (Math.abs(ymin) < symTolY && Math.abs(ymax) < symTolY && ySpan < symTolY) {
                    symBnd.getPartSurfaceGroup().addObjects(ps);
                } else if (rMax > outerDist) {
                    fsBnd.getPartSurfaceGroup().addObjects(ps);
                } else {
                    wallBnd.getPartSurfaceGroup().addObjects(ps);
                }
            }
            if (b.getPartSurfaceGroup().getObjects().isEmpty()) {
                region.getBoundaryManager().removeBoundaries(Collections.singletonList(b));
            }
        }

        // 5. Automated Mesh (Polyhedral + Prism Layer Mesher sized from prism_first_layer for y+ ~ 1)
        AutoMeshOperation autoMesh = sim.get(MeshOperationManager.class).createAutoMeshOperation(
                new String[]{
                        "star.resurfacer.ResurfacerAutoMesher",
                        "star.dualmesher.DualAutoMesher",
                        "star.prismmesher.PrismAutoMesher"
                },
                new NeoObjectVector(new Object[]{fluidPart}));
        autoMesh.setPresentationName("Automated_Poly_Prism_SA");

        double baseSize = Math.max(0.18 * cRef, 0.02);
        autoMesh.getDefaultValues().get(star.meshing.BaseSize.class).setValue(baseSize);

        // Curvature & surface growth for sharp airframe LE/TE and junctions
        SurfaceCurvature surfCurv = autoMesh.getDefaultValues().get(SurfaceCurvature.class);
        surfCurv.setNumPointsAroundCircle(72.0);

        // Global prism settings (disabled on Symmetry & Freestream via override below)
        autoMesh.getDefaultValues().get(NumPrismLayers.class).getNumLayersValue().getQuantity().setValue(numPrismLayers);
        autoMesh.getDefaultValues().get(PrismLayerStretching.class).getStretchingQuantity().setValue(prismStretch);
        double totalPrismThick = prismFirstLayer * (Math.pow(prismStretch, numPrismLayers) - 1.0) / (prismStretch - 1.0);
        PrismThickness prismThick = autoMesh.getDefaultValues().get(PrismThickness.class);
        prismThick.getRelativeOrAbsoluteOption().setSelected(GenericAbsoluteSize.Option.ABSOLUTE);
        prismThick.getAbsoluteSizeValue().setValueAndUnits(totalPrismThick, mUnit);

        // Surface control on Airframe_Wall: fine LE/TE + curvature + explicit first-layer thickness
        SurfaceCustomMeshControl wallCtrl = autoMesh.getCustomMeshControls().createSurfaceControl();
        wallCtrl.setPresentationName("Airframe_Wall_Refinement");
        wallCtrl.getGeometryObjects().setObjects(wallBnd.getPartSurfaceGroup().getObjects());
        wallCtrl.getCustomConditions().get(PartsTargetSurfaceSize.class)
                .getRelativeSizeScalar().setValue(0.08 * cRef / baseSize * 100.0);
        wallCtrl.getCustomConditions().get(PartsMinimumSurfaceSize.class)
                .getRelativeSizeScalar().setValue(0.008 * cRef / baseSize * 100.0);
        PartsCustomizePrismMesh wallPrism = wallCtrl.getCustomConditions().get(PartsCustomizePrismMesh.class);
        wallPrism.getCustomPrismOptions().setSelected(PartsCustomPrismOptions_CUSTOM());
        CustomPrismValuesManager cpvm = wallCtrl.getCustomValues().get(CustomPrismValuesManager.class);
        cpvm.get(NumPrismLayers.class).getNumLayersValue().getQuantity().setValue(numPrismLayers);
        cpvm.get(PrismLayerStretching.class).getStretchingQuantity().setValue(prismStretch);
        cpvm.get(PrismThickness.class).getRelativeOrAbsoluteOption().setSelected(GenericAbsoluteSize.Option.ABSOLUTE);
        cpvm.get(PrismThickness.class).getAbsoluteSizeValue().setValueAndUnits(totalPrismThick, mUnit);

        // Wake refinement downstream of airframe
        SurfaceCustomMeshControl wakeCtrl = autoMesh.getCustomMeshControls().createSurfaceControl();
        wakeCtrl.setPresentationName("Airframe_Wake_Refinement");
        wakeCtrl.getGeometryObjects().setObjects(wallBnd.getPartSurfaceGroup().getObjects());
        WakeRefinementSet wakeSet = wakeCtrl.getCustomConditions()
                .get(PartsWakeRefinementOption.class)
                .getWakeRefinementSetManager().createWakeRefinementSet();
        wakeSet.getDirection().setComponents(cosA, 0.0, sinA);
        wakeSet.getDistance().setValueAndUnits(4.0 * cRef, mUnit);
        wakeSet.getSize().getRelativeOrAbsoluteOption().setSelected(GenericAbsoluteSize.Option.ABSOLUTE);
        wakeSet.getSize().getAbsoluteSizeValue().setValueAndUnits(0.10 * cRef, mUnit);

        // Disable prism layers on Symmetry and Freestream
        SurfaceCustomMeshControl noPrismCtrl = autoMesh.getCustomMeshControls().createSurfaceControl();
        noPrismCtrl.setPresentationName("Disable_Prism_Sym_Farfield");
        List<PartSurface> nonWall = new ArrayList<>();
        nonWall.addAll(symBnd.getPartSurfaceGroup().getObjects());
        nonWall.addAll(fsBnd.getPartSurfaceGroup().getObjects());
        noPrismCtrl.getGeometryObjects().setObjects(nonWall);
        noPrismCtrl.getCustomConditions().get(PartsCustomizePrismMesh.class)
                .getCustomPrismOptions().setSelected(PartsCustomPrismOptions_DISABLE());

        sim.println(String.format(
                "Meshing: base=%.4f m, y1+_centroid=%.3e m, prism_first_layer=%.3e m, layers=%d, total_prism=%.4f m",
                baseSize, yPlus1Centroid, prismFirstLayer, numPrismLayers, totalPrismThick));
        autoMesh.execute();

        // 6. Verify y=0 symmetry boundary normal orientation (|n_y| > 0.999)
        verifySymmetryBoundaryNormals(sim, symBnd, symTolY);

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
        phys.enable(SpalartAllmarasModel.class);
        phys.enable(SpalartAllmarasTurbModel.class);
        phys.enable(SARCModel.class);
        phys.enable(AllYplusWallTreatment.class);

        Gas air = ((SingleComponentGasModel) phys.getModelManager().getModel(SingleComponentGasModel.class)).getMaterial();
        air.getMaterialProperties().getMaterialProperty(star.material.DynamicViscosityProperty.class)
                .setMethod(SutherlandLaw.class);
        SutherlandLaw suth = (SutherlandLaw) air.getMaterialProperties()
                .getMaterialProperty(star.material.DynamicViscosityProperty.class).getMethod();
        suth.getReferenceViscosity().setValue(1.716e-5);
        suth.getReferenceTemperature().setValue(273.15);
        suth.getSutherlandTemperature().setValue(110.4);
        ConstantSpecificHeat cpProp = (ConstantSpecificHeat) air.getMaterialProperties()
                .getMaterialProperty(star.material.SpecificHeatProperty.class).getMethod();
        cpProp.getQuantity().setValue(1004.703); // R=287.058, gamma=1.4 -> Cp = gamma*R/(gamma-1)

        region.setContinuum(phys);

        // Reference pressure set to 0 so absolute static pressure == pInf on Freestream
        phys.getReferenceValues().get(star.common.ReferencePressure.class).setValue(0.0);

        // Freestream BC: exact (M, T_inf, P_inf, alpha_deg)
        star.flow.MachNumberProfile fsMach = fsBnd.getValues().get(star.flow.MachNumberProfile.class);
        fsMach.getMethod(star.common.ConstantScalarProfileMethod.class).getQuantity().setValue(mach);
        star.flow.StaticTemperatureProfile fsTemp = fsBnd.getValues().get(star.flow.StaticTemperatureProfile.class);
        fsTemp.getMethod(star.common.ConstantScalarProfileMethod.class).getQuantity().setValue(tInf);
        star.flow.StaticPressureProfile fsPres = fsBnd.getValues().get(star.flow.StaticPressureProfile.class);
        fsPres.getMethod(star.common.ConstantScalarProfileMethod.class).getQuantity().setValue(pInf);
        star.flow.FlowDirectionProfile fsDir = fsBnd.getValues().get(star.flow.FlowDirectionProfile.class);
        fsDir.getMethod(star.common.ConstantVectorProfileMethod.class).getQuantity()
                .setComponents(flowDir[0], flowDir[1], flowDir[2]);

        // Initial conditions match freestream
        phys.getInitialConditions().get(star.flow.VelocityProfile.class)
                .getMethod(star.common.ConstantVectorProfileMethod.class).getQuantity()
                .setComponents(uInf * flowDir[0], 0.0, uInf * flowDir[2]);
        phys.getInitialConditions().get(star.flow.StaticTemperatureProfile.class)
                .getMethod(star.common.ConstantScalarProfileMethod.class).getQuantity().setValue(tInf);
        phys.getInitialConditions().get(star.flow.StaticPressureProfile.class)
                .getMethod(star.common.ConstantScalarProfileMethod.class).getQuantity().setValue(pInf);

        // Airframe wall: No-Slip Adiabatic Wall
        wallBnd.getConditions().get(WallThermalOption.class).setSelected(AdiabaticOption.Type.ADIABATIC);

        // 8. Solver settings: Steady Coupled Implicit with CFL ramp + Grid Sequencing Init
        CoupledImplicitSolver solver = sim.getSolverManager().getSolver(CoupledImplicitSolver.class);
        solver.getCflRamp().setInitialCfl(2.0);
        solver.getCflRamp().setFinalCfl(80.0);
        solver.getCflRamp().setRampIterations(300);

        GridSequencingInit gsi = sim.getSolverManager().getSolver(GridSequencingInit.class);
        gsi.setMaxLevels(4);

        // 9. Field functions normalized by q_inf (strict wet-wall export contract)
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

        // 10. Force & Moment reports normalized by FULL-AIRCRAFT (S_ref_full, c_ref, x_ref)
        // Because the mesh is the y>=0 half-model, pass S_ref_half = 0.5 * S_ref_full OR
        // multiply half-aircraft integral by symmetry_factor = 2.0:
        //   CL = 2.0 * F_L_half / (q_inf * S_ref_full)
        final double sRefHalfForReport = sRefFull / SYMMETRY_FACTOR;

        ForceCoefficientReport clRep = createForceCoeffReport(
                sim, "CL_Full", wallBnd, liftDir, rhoInf, uInf, sRefHalfForReport, pInf, ForceOption.Type.PRESSURE_AND_SHEAR);
        ForceCoefficientReport cdRep = createForceCoeffReport(
                sim, "CD_Full", wallBnd, dragDir, rhoInf, uInf, sRefHalfForReport, pInf, ForceOption.Type.PRESSURE_AND_SHEAR);
        ForceCoefficientReport cdPRep = createForceCoeffReport(
                sim, "CD_Pressure_Full", wallBnd, dragDir, rhoInf, uInf, sRefHalfForReport, pInf, ForceOption.Type.PRESSURE);
        ForceCoefficientReport cdFRep = createForceCoeffReport(
                sim, "CD_Friction_Full", wallBnd, dragDir, rhoInf, uInf, sRefHalfForReport, pInf, ForceOption.Type.SHEAR);

        MomentCoefficientReport cmyRep = sim.getReportManager().createReport(MomentCoefficientReport.class);
        cmyRep.setPresentationName("CMy_Full");
        cmyRep.getParts().setObjects(wallBnd);
        cmyRep.getDirection().setComponents(0.0, 1.0, 0.0);
        cmyRep.getOrigin().setCoordinate(mUnit, mUnit, mUnit, new DoubleVector(new double[]{xRef, yRef, zRef}));
        cmyRep.getReferenceDensity().setValue(rhoInf);
        cmyRep.getReferenceVelocity().setValue(uInf);
        cmyRep.getReferenceArea().setValue(sRefHalfForReport);
        cmyRep.getReferenceRadius().setValue(cRef);
        cmyRep.getReferencePressure().setValue(pInf);
        cmyRep.getForceOption().setSelected(ForceOption.Type.PRESSURE_AND_SHEAR);

        // y+ and local Mach quality monitors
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

        // 11. Asymptotic Cauchy stopping criteria on CL and CD
        ReportMonitor clMon = clRep.createMonitor();
        ReportMonitor cdMon = cdRep.createMonitor();

        MonitorIterationStoppingCriterion clStop = clMon.createIterationStoppingCriterion();
        clStop.setPresentationName("CL_Asymptotic_Stop");
        clStop.getCriterionOption().setSelected(MonitorIterationStoppingCriterionOption.Type.ASYMPTOTIC);
        MonitorIterationStoppingCriterionAsymptoticType clAsym =
                (MonitorIterationStoppingCriterionAsymptoticType) clStop.getCriterionType();
        clAsym.getMaxWidth().setValue(cauchyTolCl);
        clAsym.setNumberSamples(cauchySamples);

        MonitorIterationStoppingCriterion cdStop = cdMon.createIterationStoppingCriterion();
        cdStop.setPresentationName("CD_Asymptotic_Stop");
        cdStop.getCriterionOption().setSelected(MonitorIterationStoppingCriterionOption.Type.ASYMPTOTIC);
        MonitorIterationStoppingCriterionAsymptoticType cdAsym =
                (MonitorIterationStoppingCriterionAsymptoticType) cdStop.getCriterionType();
        cdAsym.getMaxWidth().setValue(cauchyTolCd);
        cdAsym.setNumberSamples(cauchySamples);

        StepStoppingCriterion stepStop =
                (StepStoppingCriterion) sim.getSolverStoppingCriterionManager().getSolverStoppingCriterion("Maximum Steps");
        stepStop.setMaximumNumberSteps(maxIters);

        // 12. Run steady coupled S-A RANS
        sim.getSimulationIterator().run();

        int finalIter = sim.getSimulationIterator().getCurrentIteration();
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

        // 13. Export wet-wall surface CSV (Airframe_Wall ONLY: x,y,z,area,nx,ny,nz,Cp,Cf_x,Cf_y,Cf_z)
        File rawTableCsv = new File(outDir, caseId + "_wall_raw.csv");
        File outWallCsv = new File(outDir, caseId + "_wall_surface.csv");
        exportWetWallSurfaceCsv(sim, wallBnd, cpFF, cfxFF, cfyFF, cfzFF, rawTableCsv, outWallCsv);

        // 14. Compute local Mach q0.995 on fluid volume via table export
        double q995Mach = computeVolumeMachQuantile(sim, region, outDir, caseId, 0.995, machMax);

        // 15. Write <case_id>_loads.json
        File loadsJson = new File(outDir, caseId + "_loads.json");
        writeLoadsJson(loadsJson, caseId, geomId, alphaDeg, mach, reynolds,
                pInf, tInf, rhoInf, uInf, muInf, qInf,
                sRefFull, cRef, xRef, yRef, zRef,
                finalIter, maxIters, convergedCauchy, clConv, cdConv,
                clVal, cdVal, cdPVal, cdFVal, cmyVal,
                yPlusMean, yPlusMax, q995Mach, machMax,
                outWallCsv.getName());

        if (saveSim) {
            File simFile = new File(outDir, caseId + ".sim");
            sim.saveState(simFile.getAbsolutePath());
        }

        sim.println(String.format(
                "=== DONE %s: iters=%d, cauchy=%s, CL=%.5f, CD=%.5f (p=%.5f, f=%.5f), CMy=%.5f, y+mean=%.2f, q995M=%.4f ===",
                caseId, finalIter, convergedCauchy, clVal, cdVal, cdPVal, cdFVal, cmyVal, yPlusMean, q995Mach));
    }

    private static GeometryPart findNewPart(Simulation sim, Set<GeometryPart> before, String label) {
        for (GeometryPart p : sim.getGeometryPartManager().getParts()) {
            if (!before.contains(p)) {
                return p;
            }
        }
        throw new RuntimeException("Boolean mesh operation produced no new GeometryPart for " + label);
    }

    private static PartsCustomPrismsOption.Type PartsCustomPrismOptions_CUSTOM() {
        return PartsCustomPrismsOption.Type.CUSTOMIZE;
    }

    private static PartsCustomPrismsOption.Type PartsCustomPrismOptions_DISABLE() {
        return PartsCustomPrismsOption.Type.DISABLE;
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
            ForceOption.Type forceOpt) {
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

    private static void verifySymmetryBoundaryNormals(Simulation sim, Boundary symBnd, double symTolY) {
        if (symBnd.getPartSurfaceGroup().getObjects().isEmpty()) {
            throw new RuntimeException("No surfaces tagged as Symmetry (y = 0 plane not detected)!");
        }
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
    }

    private static void exportWetWallSurfaceCsv(
            Simulation sim,
            Boundary wallBnd,
            FieldFunction cpFF,
            FieldFunction cfxFF,
            FieldFunction cfyFF,
            FieldFunction cfzFF,
            File rawCsv,
            File cleanCsv) {
        XyzInternalTable tbl = sim.getTableManager().createTable(XyzInternalTable.class);
        tbl.setPresentationName("WetWall_Export");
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

        // Reformat into canonical header: x, y, z, area, nx, ny, nz, Cp, Cf_x, Cf_y, Cf_z
        // where area = |A_vec| and n = A_vec / |A_vec| (outward fluid-to-wall or wall-to-fluid normalized).
        try (BufferedReader br = new BufferedReader(new FileReader(rawCsv));
             BufferedWriter bw = new BufferedWriter(new FileWriter(cleanCsv))) {
            String header = br.readLine();
            if (header == null) {
                throw new RuntimeException("Empty raw wall surface export: " + rawCsv);
            }
            bw.write("x,y,z,area,nx,ny,nz,Cp,Cf_x,Cf_y,Cf_z\n");
            String line;
            int count = 0;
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
    }

    private static double computeVolumeMachQuantile(
            Simulation sim, Region region, File outDir, String caseId, double q, double fallbackMax) {
        try {
            File tmpCsv = new File(outDir, caseId + "_mach_tmp.csv");
            XyzInternalTable tbl = sim.getTableManager().createTable(XyzInternalTable.class);
            tbl.setPresentationName("Mach_Quantile_Table");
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
            int finalIter, int maxIters, boolean convergedCauchy, boolean clConv, boolean cdConv,
            double cl, double cd, double cdP, double cdF, double cmy,
            double yPlusMean, double yPlusMax, double q995Mach, double machMax,
            String wallCsvName) {
        String json = String.format(Locale.US,
                "{\n"
                        + "  \"schema\": \"dpanel.sa_rans_case_result.v1\",\n"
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
                        + "    \"mean_yplus\": %.5f,\n"
                        + "    \"max_yplus\": %.5f,\n"
                        + "    \"q995_local_mach\": %.6f,\n"
                        + "    \"max_local_mach\": %.6f\n"
                        + "  },\n"
                        + "  \"wall_surface_csv\": \"%s\"\n"
                        + "}\n",
                caseId, geomId, alphaDeg, mach, reynolds,
                pInf, tInf, rhoInf, uInf, muInf, qInf,
                sRefFull, cRef, xRef, yRef, zRef,
                finalIter, maxIters, convergedCauchy, clConv, cdConv,
                cl, cd, cdP, cdF, cmy,
                yPlusMean, yPlusMax, q995Mach, machMax,
                wallCsvName);
        try (BufferedWriter bw = new BufferedWriter(new FileWriter(outFile))) {
            bw.write(json);
        } catch (IOException e) {
            throw new RuntimeException("Failed writing loads JSON: " + e.getMessage(), e);
        }
    }
}
