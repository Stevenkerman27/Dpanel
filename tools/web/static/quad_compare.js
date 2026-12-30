/* Modular 4-view comparison registry, dual-mode selector & renderer (Option A).
 *
 * Layout (synchronized 3D rotation, shared primary colorbar):
 *   TL: DPanel (real inviscid/baseline solver)
 *   TR: Panel surrogate (F_hat_p)
 *   BL: Actual RANS (dense surface field / 3D pressure taps / wind-tunnel integral card)
 *   BR: Combined output — toggleable between:
 *       - 'exact': DPanel + RANS head
 *       - 'fast' : DPanel surrogate + RANS head
 *
 * Loaded before app.js; exposes window.DPanelQuad with zero external deps.
 */
(function (global) {
  'use strict';

  const QUAD_VIEW_SPECS = {
    quad_cp: {
      label: 'Cp',
      unit: '壁面 Cp',
      panelKey: 'cp',
      trueKey: 'cp_rans_true',
      headKey: 'cp_rans_head',
      errKey: 'cp_err_head',
      tapPanel: 'cp_panel',
      tapTrue: 'cp_true',
      tapHead: 'cp_head',
      tapErr: 'cp_err',
      tlTitle: '左上 · DPanel Cp',
      trTitle: '右上 · DPanel 代理 Cp',
      blTitle: '左下 · 实际 RANS Cp',
      brTitleExact: '右下 · DPanel + RANS头 Cp',
      brTitleFast: '右下 · DPanel代理 + RANS头 Cp',
      physicalSigned: false,
      note: '共享色阶 Cp（左=吸力峰）',
      digits: 4,
    },
    quad_cf: {
      label: '|Cf|',
      unit: '壁面 |Cf|',
      panelKey: 'cf_panel',
      trueKey: 'cf_true',
      headKey: 'cf_head',
      errKey: 'cf_err_head',
      tlTitle: '左上 · DPanel 平板基线 |Cf|',
      trTitle: '右上 · DPanel 代理基线 |Cf|',
      blTitle: '左下 · 实际 RANS |Cf|',
      brTitleExact: '右下 · DPanel + RANS头 |Cf|',
      brTitleFast: '右下 · DPanel代理 + RANS头 |Cf|',
      physicalSigned: false,
      note: '共享色阶 |Cf|（红=高摩阻）',
      digits: 5,
    },
    quad_cf_stream: {
      label: 'Cf_s',
      unit: '流向摩阻 Cf_s',
      panelKey: 'cf_stream_panel',
      trueKey: 'cf_stream_true',
      headKey: 'cf_stream_head',
      errKey: 'cf_stream_err',
      tlTitle: '左上 · DPanel 平板基线 Cf_s',
      trTitle: '右上 · DPanel 代理基线 Cf_s',
      blTitle: '左下 · 实际 RANS Cf_s',
      brTitleExact: '右下 · DPanel + RANS头 Cf_s',
      brTitleFast: '右下 · DPanel代理 + RANS头 Cf_s',
      physicalSigned: true,
      note: '蓝=分离回流 (Cf_s<0) · 白=0 · 红=附着',
      digits: 5,
    },
    quad_mach: {
      label: 'M_loc',
      unit: '局部马赫数 M_loc',
      panelKey: 'mach_panel',
      trueKey: 'mach_true',
      headKey: 'mach_head',
      errKey: 'mach_err',
      tapPanel: 'mach_panel',
      tapTrue: 'mach_true',
      tapHead: 'mach_head',
      tapErr: 'mach_err',
      tlTitle: '左上 · DPanel M_loc',
      trTitle: '右上 · DPanel 代理 M_loc',
      blTitle: '左下 · 实际 RANS M_loc',
      brTitleExact: '右下 · DPanel + RANS头 M_loc',
      brTitleFast: '右下 · DPanel代理 + RANS头 M_loc',
      physicalSigned: false,
      note: '共享色阶 M_loc（红=跨音速加速区）',
      digits: 3,
    },
    quad_cd_density: {
      label: 'f_D',
      unit: '局部阻力密度 dCD/dA',
      panelKey: 'cd_dens_panel',
      trueKey: 'cd_dens_true',
      headKey: 'cd_dens_head',
      errKey: 'cd_dens_err',
      tlTitle: '左上 · DPanel 阻力密度 f_D',
      trTitle: '右上 · DPanel 代理阻力密度 f_D',
      blTitle: '左下 · 实际 RANS 阻力密度 f_D',
      brTitleExact: '右下 · DPanel + RANS头 f_D',
      brTitleFast: '右下 · DPanel代理 + RANS头 f_D',
      physicalSigned: true,
      note: '蓝=前缘推力 (f_D<0) · 红=阻力 (f_D>0)',
      digits: 4,
    },
    quad_delta_cp: {
      label: 'ΔCp',
      unit: '黏性压力修正 ΔCp',
      panelKey: 'cp_delta_panel',
      trueKey: 'cp_delta_true',
      headKey: 'cp_delta',
      errKey: 'cp_delta_err',
      tapPanel: 'delta_panel',
      tapTrue: 'delta_true',
      tapHead: 'delta_head',
      tapErr: 'delta_err',
      tlTitle: '左上 · DPanel 吸力饱和 ΔCp_sat',
      trTitle: '右上 · 代理吸力饱和 ΔCp_sat',
      blTitle: '左下 · 实际 RANS 残差 ΔCp_true',
      brTitleExact: '右下 · DPanel + RANS头 ΔCp',
      brTitleFast: '右下 · DPanel代理 + RANS头 ΔCp',
      physicalSigned: true,
      note: '蓝=增吸力修正 (<0) · 红=降吸力修正 (>0)',
      digits: 4,
    },
  };

  function isQuadView(key) {
    return Object.prototype.hasOwnProperty.call(QUAD_VIEW_SPECS, key);
  }

  function cvBadgeText(info) {
    if (!info) return '';
    if (info.is_oof) return '严格未见 OOF';
    if (info.cv_mode === 'one_fold_overfit') {
      const f = info.cv_fold != null ? ('fold_' + info.cv_fold) : '单折';
      return f + ' 过拟合/非 OOF';
    }
    if (info.ckpt_rel) return '非 OOF / 外推';
    return '';
  }

  function resolveDatasetBundle(result, requestedInput) {
    const dc = result?.dataset_case || {};
    const mo = dc.mode_outputs || {};
    const exactBundle = mo.exact || {
      fields: result?.field || {},
      loads: dc.loads || {},
      metrics: dc.metrics || {},
      guards: dc.guards || {},
    };
    const fastBundle = mo.fast || null;
    const hasFast = Boolean(fastBundle && fastBundle.fields && fastBundle.fields.cp_rans_head);
    const activeInput = (requestedInput === 'fast' && hasFast) ? 'fast' : 'exact';
    const activeBundle = activeInput === 'fast' ? fastBundle : exactBundle;
    return {
      activeInput,
      isFast: activeInput === 'fast',
      hasFast,
      hasSurrogate: Boolean(fastBundle?.fields?.cp),
      exact: exactBundle,
      fast: fastBundle,
      active: activeBundle,
      fields: activeBundle.fields || result?.field || {},
      loads: activeBundle.loads || dc.loads || {},
      metrics: activeBundle.metrics || dc.metrics || {},
      guards: activeBundle.guards || dc.guards || {},
      modelInfo: dc.model_info || {},
      surrogateInfo: dc.surrogate_info || null,
      caseInfo: dc.case_info || {},
      headLabel: activeInput === 'fast' ? 'DPanel代理 + RANS头' : 'DPanel + RANS头',
      headInputLabel: activeInput === 'fast' ? 'DPanel代理' : 'DPanel',
    };
  }

  function resolveSingleFieldArray(result, viewMode, headInput) {
    const bundle = resolveDatasetBundle(result, headInput);
    const exactFields = bundle.exact.fields || result?.field || {};
    const fastFields = bundle.fast?.fields || null;
    if (viewMode === 'cp_surrogate') {
      return fastFields ? (fastFields.cp || null) : null;
    }
    if (['cp_rans_head', 'cp_delta', 'cp_err_head', 'cf_head'].includes(viewMode)) {
      return bundle.fields[viewMode] || result?.field?.[viewMode] || null;
    }
    if (viewMode === 'cp' && result?.dataset_case && exactFields.cp) {
      return exactFields.cp;
    }
    return result?.field?.[viewMode] || bundle.fields[viewMode] || null;
  }

  function buildQuadScene(result, viewMode, headInput, toHalfModelScene) {
    const spec = QUAD_VIEW_SPECS[viewMode];
    if (!spec) return null;
    const baseField = result?.field;
    if (!baseField || !baseField.vertices || !baseField.faces) return null;
    const bundle = resolveDatasetBundle(result, headInput);
    const exactF = bundle.exact.fields || baseField;
    const fastF = bundle.fast?.fields || null;
    const activeF = bundle.fields || baseField;
    const headArr = activeF[spec.headKey];
    if (!headArr && !bundle.caseInfo.live_fixed) return null;

    return toHalfModelScene({
      vertices: baseField.vertices,
      faces: baseField.faces,
      wake: baseField.wake_faces || [],
      wakeStrands: baseField.wake_strands || [],
      softWake: baseField.soft_wake || [],
      trailingEdges: baseField.trailing_edges || [],
      mode: 'quad_compare',
      quadKey: viewMode,
      spec,
      bundle,
      panelArr: exactF[spec.panelKey] || null,
      surrogateArr: fastF ? (fastF[spec.panelKey] || null) : null,
      trueArr: exactF[spec.trueKey] || null,
      headArr,
      errArr: activeF[spec.errKey] || null,
      taps3d: (spec.tapTrue && activeF.taps_3d && activeF.taps_3d[spec.tapTrue]) ? activeF.taps_3d : null,
      taps3dSurrogate: (spec.tapPanel && fastF?.taps_3d && fastF.taps_3d[spec.tapPanel]) ? fastF.taps_3d : null,
      mirror: false,
      fitFacesOnly: true,
    });
  }

  function viewHintText(result, viewMode, headInput, isPreview) {
    const bundle = resolveDatasetBundle(result, headInput);
    const inp = bundle.headInputLabel;
    const map = {
      quad_cp: '左上: DPanel · 右上: DPanel代理 · 左下: 实际RANS · 右下: ' + inp + '+RANS头（壁面 Cp）',
      quad_cf: '左上: DPanel基线 · 右上: 代理基线 · 左下: 实际RANS · 右下: ' + inp + '+RANS头（|Cf|）',
      quad_cf_stream: '左上: DPanel基线 · 右上: 代理基线 · 左下: 实际RANS · 右下: ' + inp + '+RANS头（蓝=分离回流 Cf_s<0）',
      quad_mach: '左上: DPanel · 右上: DPanel代理 · 左下: 实际RANS · 右下: ' + inp + '+RANS头（局部马赫数 M_loc）',
      quad_cd_density: '左上: DPanel · 右上: 代理 · 左下: 实际RANS · 右下: ' + inp + '+RANS头（局部阻力密度 f_D）',
      quad_delta_cp: '左上: DPanel饱和修正 · 右上: 代理饱和修正 · 左下: 真实ΔCp · 右下: ' + inp + '+RANS头 ΔCp',
      cp: result?.dataset_case?.case_info?.dataset === 'freeass_showcase'
        ? (result?.field?.wake_faces?.length ? '壁面 Cp · 3D 尾迹（左键旋转 · 右键平移 · 滚轮缩放）' : '壁面 Cp')
        : (result?.dataset_case ? 'DPanel 壁面 Cp' : '壁面 Cp'),
      cp_surrogate: 'DPanel 代理 (F̂p) 预测 Cp',
      cp_rans_head: bundle.headLabel + ' 预测 Cp',
      cp_delta: bundle.headLabel + ' 修正 ΔCp',
      cp_rans_true: isPreview
        ? ('RANS 投影 Cp + ' + (result?.dataset_case?.case_info?.mesh_version || '当前网格配置') + ' 网格（左键旋转 · 右键平移 · 滚轮缩放）')
        : 'RANS 真值 Cp（去锯齿投影）',
      cp_err_head: bundle.headLabel + ' 误差（预测 − 真值）',
      cf_head: bundle.headLabel + ' 壁面 |Cf|',
      cf_true: 'RANS 真值壁面 |Cf|',
    };
    return map[viewMode] || null;
  }

  function _drawPlaceholder(ctx, x, y, w, h, title, lines, accent) {
    ctx.save();
    const boxW = Math.min(310, w - 28);
    const boxH = 44 + lines.length * 18;
    const bx = x + 14;
    const by = y + 54;
    ctx.fillStyle = 'rgba(15, 21, 30, 0.82)';
    ctx.strokeStyle = accent || '#475569';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.roundRect ? ctx.roundRect(bx, by, boxW, boxH, 6) : ctx.rect(bx, by, boxW, boxH);
    ctx.fill();
    ctx.stroke();
    ctx.font = '600 12px "Microsoft YaHei", sans-serif';
    ctx.fillStyle = accent || '#cbd5e1';
    ctx.fillText(title, bx + 12, by + 22);
    ctx.font = '11px Consolas, "Microsoft YaHei", sans-serif';
    ctx.fillStyle = '#cbd5e1';
    lines.forEach((ln, idx) => ctx.fillText(ln, bx + 12, by + 42 + idx * 18));
    ctx.restore();
  }

  function _subtitles(scene) {
    const qk = scene.quadKey;
    const b = scene.bundle;
    const exM = b.exact.metrics || {};
    const exL = b.exact.loads || {};
    const actM = b.metrics || {};
    const actL = b.loads || {};
    const actG = b.guards || {};
    const surrInfo = b.surrogateInfo || {};
    const vp = surrInfo.vs_panel || {};
    const faL = b.fast?.loads || {};
    const faM = b.fast?.metrics || {};
    const ci = b.caseInfo || {};
    const isTapOnly = !scene.trueArr && Boolean(scene.taps3d);
    const fmt = (v, d) => (v == null || !Number.isFinite(Number(v)) ? '-' : Number(v).toFixed(d));

    const tl = [], tr = [], bl = [], br = [];
    if (qk === 'quad_cp') {
      if (exM.cp_rmse_panel != null) tl.push('RMSE vs 真值 ' + fmt(exM.cp_rmse_panel, 4));
      else if (exM.tap_rmse_panel != null) tl.push('测点RMSE ' + fmt(exM.tap_rmse_panel, 4));
      if (exL.panel_inviscid?.CL != null) tl.push('CL ' + fmt(exL.panel_inviscid.CL, 4));
      if (ci.wake_groups != null && Number(ci.wake_groups) > 0) tl.push('后缘组 ' + ci.wake_groups);

      if (b.hasSurrogate) {
        if (vp.cp_rmse_vs_panel != null) tr.push('vs DPanel ' + fmt(vp.cp_rmse_vs_panel, 4));
        if (faM.cp_rmse_panel != null) tr.push('vs 真值 ' + fmt(faM.cp_rmse_panel, 4));
        if (faL.panel_inviscid?.CL != null) tr.push('CL ' + fmt(faL.panel_inviscid.CL, 4));
      }

      if (exL.rans_true?.CL != null) bl.push('CL ' + fmt(exL.rans_true.CL, 4));
      if (isTapOnly) bl.push('3D 稀疏测压点 (' + (ci.n_taps || 0) + ' 个)');

      if (actM.cp_rmse_head != null) br.push('RMSE vs 真值 ' + fmt(actM.cp_rmse_head, 4));
      else if (actM.tap_rmse_head != null) br.push('测点RMSE ' + fmt(actM.tap_rmse_head, 4));
      if (actM.cp_p95_err != null) br.push('P95|err| ' + fmt(actM.cp_p95_err, 4));
      if (actL.rans_head?.CL != null) br.push('CL ' + fmt(actL.rans_head.CL, 4));
      if (actG.pred_cd_err_counts != null) br.push('风险 ' + fmt(actG.pred_cd_err_counts, 1) + 'cts');
    } else if (qk === 'quad_cf') {
      if (exM.cf_rmse_base != null) tl.push('Cf RMSE ' + fmt(exM.cf_rmse_base, 5));
      if (faM.cf_rmse_base != null) tr.push('Cf RMSE ' + fmt(faM.cf_rmse_base, 5));
      if (actM.cf_rmse_head != null) br.push('Cf RMSE ' + fmt(actM.cf_rmse_head, 5));
      if (actL.rans_head?.CD_friction != null) br.push('CDf ' + (actL.rans_head.CD_friction * 1e4).toFixed(1) + ' cts');
    } else if (qk === 'quad_cf_stream') {
      if (actM.sep_area_frac_true != null) bl.push('分离区 ' + (actM.sep_area_frac_true * 100).toFixed(2) + '%');
      if (actM.sep_area_frac_head != null) br.push('分离区 ' + (actM.sep_area_frac_head * 100).toFixed(2) + '%');
      if (actM.cf_stream_rmse_head != null) br.push('RMSE ' + fmt(actM.cf_stream_rmse_head, 5));
    } else if (qk === 'quad_mach') {
      if (exM.mach_rmse_panel != null) tl.push('M_loc RMSE ' + fmt(exM.mach_rmse_panel, 4));
      if (faM.mach_rmse_panel != null) tr.push('M_loc RMSE ' + fmt(faM.mach_rmse_panel, 4));
      if (actM.mach_rmse_head != null) br.push('M_loc RMSE ' + fmt(actM.mach_rmse_head, 4));
      if (actG.max_local_mach != null) br.push('max ' + fmt(actG.max_local_mach, 3));
      if (actG.shock_onset_warning != null) br.push(actG.shock_onset_warning ? '激波告警' : '无激波');
    } else if (qk === 'quad_cd_density') {
      if (exM.cd_dens_rmse_panel != null) tl.push('RMSE ' + fmt(exM.cd_dens_rmse_panel, 4));
      if (faM.cd_dens_rmse_panel != null) tr.push('RMSE ' + fmt(faM.cd_dens_rmse_panel, 4));
      if (exL.rans_true?.CD != null) bl.push('CD ' + (exL.rans_true.CD * 1e4).toFixed(1) + ' cts');
      if (actL.rans_head?.CD != null) br.push('CD ' + (actL.rans_head.CD * 1e4).toFixed(1) + ' cts');
    } else if (qk === 'quad_delta_cp') {
      if (actG.suction_saturation) tl.push('Kirchhoff 吸力饱和已启用');
      if (actM.cp_rmse_head != null) br.push('RMSE ' + fmt(actM.cp_rmse_head, 4));
    }
    return { tl, tr, bl, br };
  }

  function drawQuadCompare(ctx, deps, scene, width, height) {
    const halfW = width / 2;
    const halfH = height / 2;
    const spec = scene.spec;
    const b = scene.bundle;
    const isTapOnly = !scene.trueArr && Boolean(scene.taps3d);
    const isIntegralOnly = !scene.trueArr && !scene.taps3d;

    const physRefs = isTapOnly
      ? [scene.panelArr, scene.surrogateArr, scene.headArr, scene.taps3d[spec.tapTrue]]
      : [scene.panelArr, scene.surrogateArr, scene.trueArr, scene.headArr];
    const sharedBounds = deps.computeArrayBounds(
      physRefs.filter(Boolean),
      Boolean(spec.physicalSigned),
      Boolean(deps.isFullRange()),
      0.99
    );

    const renderQuad = (qx, qy, arr, opts) => {
      ctx.save();
      ctx.beginPath();
      ctx.rect(qx, qy, halfW, halfH);
      ctx.clip();
      ctx.translate(qx, qy);
      const sc = arr
        ? {
            vertices: scene.vertices,
            faces: scene.faces,
            cp: arr,
            mode: 'cp',
            mirror: Boolean(scene.mirror),
            sensitivity: Boolean(opts.signed),
            wake: opts.showWake ? (scene.wake || []) : [],
            wakeStrands: opts.showWake ? (scene.wakeStrands || []) : [],
            softWake: opts.showWake ? (scene.softWake || []) : [],
            trailingEdges: opts.showWake ? (scene.trailingEdges || []) : [],
          }
        : {
            vertices: scene.vertices,
            faces: scene.faces,
            mode: 'plain',
            mirror: Boolean(scene.mirror),
            sensitivity: false,
            wake: opts.showWake ? (scene.wake || []) : [],
            wakeStrands: opts.showWake ? (scene.wakeStrands || []) : [],
            softWake: opts.showWake ? (scene.softWake || []) : [],
            trailingEdges: opts.showWake ? (scene.trailingEdges || []) : [],
          };
      deps.renderScene(sc, halfW, halfH, {
        boundsOverride: opts.bounds,
        skipLegend: true,
        overlays: false,
        showTrailingEdges: Boolean(opts.showWake),
        panScale: 0.5,
      });
      if (opts.tapVals && opts.tapSrc) {
        deps.drawTapsOverlay(ctx, opts.tapSrc.xyz, opts.tapVals, halfW, halfH, opts.bounds, Boolean(opts.signed), { mirror: Boolean(scene.mirror), panScale: 0.5 });
      }
      ctx.restore();
    };

    // Option A layout:
    // TL: DPanel | TR: Panel surrogate | BL: Actual RANS | BR: DPanel(/Surrogate) + RANS head
    renderQuad(0, 0, scene.panelArr, { bounds: sharedBounds, signed: spec.physicalSigned, showWake: true });
    renderQuad(halfW, 0, scene.surrogateArr, { bounds: sharedBounds, signed: spec.physicalSigned });
    renderQuad(0, halfH, scene.trueArr, {
      bounds: sharedBounds,
      signed: spec.physicalSigned,
      tapSrc: scene.taps3d,
      tapVals: isTapOnly ? scene.taps3d[spec.tapTrue] : null,
    });
    renderQuad(halfW, halfH, scene.headArr, {
      bounds: sharedBounds,
      signed: spec.physicalSigned,
    });

    if (!scene.panelArr) {
      _drawPlaceholder(ctx, 0, 0, halfW, halfH, '固定尾迹未通过',
        [(b.caseInfo.solve_error || '无有效解').slice(0, 46)], '#fb923c');
    }
    if (!scene.headArr) {
      _drawPlaceholder(ctx, halfW, halfH, halfW, halfH, '暂无 RANS 修正预测',
        [(b.modelInfo.error || (b.caseInfo.solve_error ? '缺少有效的固定尾迹解' : '没有兼容权重')).slice(0, 44)], '#94a3b8');
    }
    if (!scene.surrogateArr) {
      const errTxt = b.surrogateInfo?.error || (b.caseInfo.solve_error ? '本次未推理' : '没有兼容的代理权重');
      _drawPlaceholder(ctx, halfW, 0, halfW, halfH, '暂无可用 DPanel 代理 (F̂p)', [errTxt.slice(0, 44)], '#94a3b8');
    }

    const ci = b.caseInfo || {};
    if (isIntegralOnly && ci.dataset !== 'benchmark_track1') {
      const lt = b.loads.rans_true || {};
      const lh = b.loads.rans_head || {};
      const fmt = (v, d) => (v == null || !Number.isFinite(Number(v)) ? '-' : Number(v).toFixed(d));
      deps.drawIntegralCard(ctx, 14, halfH + 54, Math.min(280, halfW - 28), 88, '风洞/积分真值（无壁面场）', [
        'CL  = ' + fmt(lt.CL, 4),
        'CD  = ' + (lt.CD == null ? '-' : (Number(lt.CD) * 1e4).toFixed(1) + ' cts'),
        'CMy = ' + fmt(lt.CM_y, 4),
      ], '#f59e0b');
      const dcl = (lt.CL != null && lh.CL != null) ? (lh.CL - lt.CL) : null;
      const dcd = (lt.CD != null && lh.CD != null) ? ((lh.CD - lt.CD) * 1e4) : null;
      if (scene.headArr) deps.drawIntegralCard(ctx, halfW + 14, halfH + 54, Math.min(290, halfW - 28), 88, '组合载荷误差 (' + b.headInputLabel + '+RANS头 − 真值)', [
        'ΔCL = ' + (dcl == null ? '-' : (dcl >= 0 ? '+' : '') + dcl.toFixed(4)),
        'ΔCD = ' + (dcd == null ? '-' : (dcd >= 0 ? '+' : '') + dcd.toFixed(1) + ' cts'),
        '来源 = ' + cvBadgeText(b.modelInfo),
      ], '#ef4444');
    } else if (isIntegralOnly && ci.dataset === 'benchmark_track1') {
      const li = b.loads.panel_inviscid || {};
      const lh = b.loads.rans_head || {};
      const fmt = (v, d) => (v == null || !Number.isFinite(Number(v)) ? '-' : Number(v).toFixed(d));
      deps.drawIntegralCard(ctx, 14, halfH + 54, Math.min(280, halfW - 28), 88, '无真值（白盒基准 · 仅对比预测）', [
        'DPanel CL  = ' + fmt(li.CL, 4),
        'RANS头 CL  = ' + fmt(lh.CL, 4),
        'RANS头 CD  = ' + (lh.CD == null ? '-' : (Number(lh.CD) * 1e4).toFixed(1) + ' cts'),
      ], '#64748b');
    }

    // Subtle accent border around active BR combined quadrant
    ctx.save();
    ctx.strokeStyle = b.isFast ? 'rgba(56, 189, 248, 0.55)' : 'rgba(88, 201, 138, 0.45)';
    ctx.lineWidth = 2;
    ctx.strokeRect(halfW + 1, halfH + 1, halfW - 2, halfH - 2);

    // Grid dividers
    ctx.strokeStyle = '#334155';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(halfW, 0); ctx.lineTo(halfW, height);
    ctx.moveTo(0, halfH); ctx.lineTo(width, halfH);
    ctx.stroke();

    const subs = _subtitles(scene);
    const drawHeader = (hx, hy, title, sub, titleColor) => {
      ctx.font = '600 12.5px "Microsoft YaHei", sans-serif';
      ctx.fillStyle = titleColor || '#e5edf7';
      ctx.fillText(title, hx + 12, hy + 22);
      if (sub) {
        ctx.font = '11px Consolas, "Microsoft YaHei", sans-serif';
        ctx.fillStyle = '#92a8c2';
        ctx.fillText(sub, hx + 12, hy + 39);
      }
    };
    const surrBadge = b.surrogateInfo?.ckpt_rel ? (' · ' + cvBadgeText(b.surrogateInfo)) : '';
    const headBadge = cvBadgeText(b.modelInfo);
    const brTitle = (b.isFast ? spec.brTitleFast : spec.brTitleExact) + (headBadge ? (' (' + headBadge + ')') : '');

    drawHeader(0, 0, spec.tlTitle + (b.caseInfo.live_fixed ? ' · 固定尾迹' : ''), subs.tl.join(' · '));
    drawHeader(halfW, 0, spec.trTitle + surrBadge, subs.tr.join(' · '), '#7dd3fc');
    const isBenchT1 = ci.dataset === 'benchmark_track1';
    const sourceTitle = isBenchT1 ? '左下 · 无 RANS 真值（白盒基准）'
      : isIntegralOnly ? '左下 · 数据集载荷' : isTapOnly ? spec.blTitle + ' (测压点)'
      : b.caseInfo.interpolated_cp && scene.quadKey === 'quad_cp' ? '左下 · 测点插值 Cp' : spec.blTitle;
    drawHeader(0, halfH, sourceTitle, subs.bl.join(' · '), '#fbbf24');
    drawHeader(halfW, halfH, brTitle, subs.br.join(' · '), b.isFast ? '#7dd3fc' : '#6ee7b7');
    ctx.restore();

    // Shared colorbar for all 4 quadrants (Option A uses consistent physical scale).
    const leg = deps.el('legend');
    leg.classList.remove('hidden');
    leg.classList.remove('quad-physical');
    leg.classList.toggle('signed', Boolean(spec.physicalSigned));
    deps.el('cpMax').textContent = sharedBounds.lo.toPrecision(spec.digits);
    deps.el('cpMin').textContent = sharedBounds.hi.toPrecision(spec.digits);
    leg.querySelector('.legend-note').textContent =
      spec.note + (sharedBounds.clipped ? ' · 截断' : (deps.isFullRange() ? ' · 全范围' : ''));

    const errLeg = deps.el('errorLegend');
    if (errLeg) errLeg.classList.add('hidden');
    deps.drawAxes(width, height);
  }

  function buildDatasetResultRows(result, headInput, fmt) {
    const b = resolveDatasetBundle(result, headInput);
    const ci = b.caseInfo;
    const mi = b.modelInfo;
    const si = b.surrogateInfo;
    const exL = b.exact.loads || {};
    const faL = b.fast?.loads || {};
    const exM = b.exact.metrics || {};
    const faM = b.fast?.metrics || {};
    const actG = b.guards || {};
    const fmtTri = (obj) => obj
      ? ('CL ' + fmt(obj.CL, 4) + ' / CD ' + (obj.CD == null ? '-' : (Number(obj.CD) * 1e4).toFixed(1) + 'cts') + ' / CMy ' + fmt(obj.CM_y, 4))
      : '-';

    const rows = [
      ['数据集 / 几何 / 算例', (ci.dataset || '-') + ' / ' + (ci.geom_name || '-') + ' / ' + (ci.case_name || '-'), false],
      ['工况 (α / M / Re)', Number(ci.alpha_deg).toFixed(2) + '° / ' + Number(ci.mach).toFixed(3) + ' / ' + Number(ci.reynolds).toExponential(2), false],
      ['RANS 头检查点', (mi.ckpt_rel || '-') + ' (' + (mi.feature_version || '-') + ', ep=' + (mi.best_epoch ?? '-') + ', ' + cvBadgeText(mi) + ')', !mi.is_oof],
    ];
    const isBenchT1 = ci.dataset === 'benchmark_track1';
    if (ci.live_fixed) {
      rows.push(['固定尾迹', ci.solve_error || (ci.cache_hit ? '缓存命中' : '实时求解'), Boolean(ci.solve_error)]);
      rows.push(['网格 / 来源', ci.n_faces + ' 面 · ' + ci.export_mode, false]);
      if (mi.error) rows.push(['修正头状态', mi.error, true]);
      if (si?.pair_error) rows.push(['组合状态', si.pair_error, true]);
    }
    if (si && si.ckpt_rel && !si.error) {
      const vp = si.vs_panel || {};
      rows.push([
        'DPanel 代理检查点',
        si.ckpt_rel + ' (' + (si.feature_version || '-') + ', ep=' + (si.best_epoch ?? '-') + ', ' + cvBadgeText(si)
          + (vp.cp_rmse_vs_panel != null ? ', vs DPanel Cp RMSE ' + fmt(vp.cp_rmse_vs_panel, 4) : '') + ')',
        !si.is_oof,
      ]);
    } else if (si && si.error) {
      rows.push(['DPanel 代理状态', si.error, true]);
    }
    if (exL.rans_head) rows.push(['当前 RANS 头输入', b.headLabel + (b.hasFast ? '（可在视口顶部实时切换）' : ''), false]);
    rows.push(['无粘 DPanel', fmtTri(exL.panel_inviscid), false]);
    if (b.hasSurrogate) rows.push(['DPanel 代理 (F̂p)', fmtTri(faL.panel_inviscid), false]);
    rows.push(['DPanel + 平板 Cf 基线', fmtTri(exL.panel_baseline), false]);
    rows.push(['DPanel + RANS 头', fmtTri(exL.rans_head), false]);
    if (b.hasFast) rows.push(['DPanel代理 + RANS 头', fmtTri(faL.rans_head), false]);
    if (!isBenchT1) rows.push(['RANS / 风洞真值', fmtTri(exL.rans_true), false]);

    if (exM.cp_rmse_head != null) {
      const tail = b.hasFast && faM.cp_rmse_head != null ? (' ｜ 代理+头 ' + fmt(faM.cp_rmse_head, 4)) : '';
      rows.push(['壁面 Cp RMSE', 'DPanel ' + fmt(exM.cp_rmse_panel, 4) + ' → DPanel+头 ' + fmt(exM.cp_rmse_head, 4) + tail, false]);
    }
    if (exM.cf_rmse_head != null) {
      const tail = b.hasFast && faM.cf_rmse_head != null ? (' ｜ 代理+头 ' + fmt(faM.cf_rmse_head, 5)) : '';
      rows.push(['壁面 Cf RMSE', '基线 ' + fmt(exM.cf_rmse_base, 5) + ' → DPanel+头 ' + fmt(exM.cf_rmse_head, 5) + tail, false]);
    }
    if (exM.tap_rmse_head != null) {
      const tail = b.hasFast && faM.tap_rmse_head != null ? (' ｜ 代理+头 ' + fmt(faM.tap_rmse_head, 4)) : '';
      rows.push(['测压点 Cp RMSE (' + (ci.n_taps || 0) + '点)', 'DPanel ' + fmt(exM.tap_rmse_panel, 4) + ' → DPanel+头 ' + fmt(exM.tap_rmse_head, 4) + tail, false]);
    }
    if (actG.ood_warning != null || actG.shock_onset_warning != null) {
      rows.push([
        '护栏 [' + b.headInputLabel + '] (OOD / 激波)',
        (actG.ood_warning ? 'OOD告警' : '域内') + ' (conf=' + fmt(actG.confidence, 3) + ') / '
          + (actG.shock_onset_warning ? '激波告警' : '无激波') + ' (max M_loc=' + fmt(actG.max_local_mach, 3) + ')',
        Boolean(actG.ood_warning || actG.shock_onset_warning),
      ]);
    }
    return rows;
  }

  global.DPanelQuad = {
    QUAD_VIEW_SPECS,
    isQuadView,
    cvBadgeText,
    resolveDatasetBundle,
    resolveSingleFieldArray,
    buildQuadScene,
    viewHintText,
    drawQuadCompare,
    buildDatasetResultRows,
  };
})(window);
