<template>
  <div class="research-page">
    <el-tabs v-model="activeTab" type="border-card">
      <!-- Tab 1: Factor Library -->
      <el-tab-pane label="因子库" name="factors">
        <el-row :gutter="16">
          <el-col :span="16">
            <el-card shadow="never">
              <template #header>
                <div class="card-header-row">
                  <span class="card-title">因子列表</span>
                  <div style="display:flex;gap:8px;align-items:center">
                    <el-select
                      v-model="factorCategoryFilter"
                      placeholder="全部分类"
                      clearable
                      size="small"
                      style="width:130px"
                      @change="onFactorCategoryChange"
                    >
                      <el-option label="价量因子" value="price_volume" />
                      <el-option label="财务因子" value="financial" />
                      <el-option label="微观结构" value="microstructure" />
                      <el-option label="自定义" value="custom" />
                    </el-select>
                    <el-button size="small" @click="loadFactors" :loading="researchStore.loading">
                      刷新
                    </el-button>
                  </div>
                </div>
              </template>
              <FactorTable
                :factors="researchStore.factors"
                :selectable="true"
                @select="selectedFactors = $event"
              />
            </el-card>
          </el-col>

          <!-- IC Calculation Panel -->
          <el-col :span="8">
            <el-card shadow="never">
              <template #header><span class="card-title">IC 分析</span></template>
              <el-form size="small" label-width="80px">
                <el-form-item label="股票池">
                  <el-select v-model="icForm.universePreset" style="width:100%">
                    <el-option label="沪深300" value="CSI300" />
                    <el-option label="中证500" value="CSI500" />
                  </el-select>
                </el-form-item>
                <el-form-item label="日期区间">
                  <el-date-picker
                    v-model="icForm.dateRange"
                    type="daterange"
                    range-separator="~"
                    start-placeholder="开始"
                    end-placeholder="结束"
                    value-format="YYYY-MM-DD"
                    style="width:100%"
                  />
                </el-form-item>
                <el-form-item>
                  <el-button
                    type="primary"
                    style="width:100%"
                    :disabled="selectedFactors.length === 0"
                    :loading="computingIC"
                    @click="handleComputeIC"
                  >
                    计算 IC (已选 {{ selectedFactors.length }} 个因子)
                  </el-button>
                </el-form-item>
              </el-form>

              <!-- IC Results -->
              <template v-if="researchStore.icReports.length > 0">
                <el-divider>IC 结果</el-divider>
                <el-table :data="researchStore.icReports" size="small" stripe>
                  <el-table-column prop="factor_name" label="因子" show-overflow-tooltip />
                  <el-table-column prop="ic" label="IC" width="75">
                    <template #default="{ row }">
                      <span :class="row.ic >= 0 ? 'text-green' : 'text-red'">
                        {{ row.ic.toFixed(4) }}
                      </span>
                    </template>
                  </el-table-column>
                  <el-table-column prop="icir" label="ICIR" width="75">
                    <template #default="{ row }">
                      <span :class="row.icir >= 0 ? 'text-green' : 'text-red'">
                        {{ row.icir.toFixed(4) }}
                      </span>
                    </template>
                  </el-table-column>
                  <el-table-column prop="rank_ic" label="RankIC" width="80">
                    <template #default="{ row }">{{ row.rank_ic.toFixed(4) }}</template>
                  </el-table-column>
                </el-table>
              </template>
            </el-card>
          </el-col>
        </el-row>
      </el-tab-pane>

      <!-- Tab 2: Model Training -->
      <el-tab-pane label="模型训练" name="train">
        <el-row :gutter="16">
          <el-col :span="10">
            <el-card shadow="never">
              <template #header><span class="card-title">训练配置</span></template>
              <el-form
                ref="trainFormRef"
                :model="trainForm"
                label-width="90px"
                size="small"
              >
                <el-form-item label="实验名称" prop="experiment_name">
                  <el-input v-model="trainForm.experiment_name" placeholder="如: lgbm_csi300_2023" />
                </el-form-item>
                <el-form-item label="模型类型" prop="model_type">
                  <el-select v-model="trainForm.model_type" style="width:100%">
                    <el-option label="LightGBM" value="lightgbm" />
                    <el-option label="XGBoost" value="xgboost" />
                    <el-option label="LSTM" value="lstm" />
                    <el-option label="Transformer" value="transformer" />
                  </el-select>
                </el-form-item>
                <el-form-item label="股票池">
                  <el-select v-model="trainForm.universePreset" style="width:100%">
                    <el-option label="沪深300" value="CSI300" />
                    <el-option label="中证500" value="CSI500" />
                    <el-option label="中证1000" value="CSI1000" />
                  </el-select>
                </el-form-item>
                <el-form-item label="训练区间">
                  <el-date-picker
                    v-model="trainForm.dateRange"
                    type="daterange"
                    range-separator="~"
                    start-placeholder="开始"
                    end-placeholder="结束"
                    value-format="YYYY-MM-DD"
                    style="width:100%"
                  />
                </el-form-item>

                <!-- Factor selection -->
                <el-form-item label="选择因子">
                  <el-button size="small" @click="showFactorSelectDialog = true">
                    选择因子 (已选 {{ trainForm.factor_names.length }} 个)
                  </el-button>
                </el-form-item>

                <!-- Advanced Hyperparams -->
                <el-collapse>
                  <el-collapse-item title="高级超参数" name="hyperparams">
                    <el-form-item label="学习率">
                      <el-input-number
                        v-model="trainForm.hyperparams.learning_rate as number"
                        :min="0.001" :max="1" :step="0.01" :precision="3"
                        style="width:100%"
                      />
                    </el-form-item>
                    <el-form-item label="树的数量">
                      <el-input-number
                        v-model="trainForm.hyperparams.n_estimators as number"
                        :min="10" :max="2000" :step="50"
                        style="width:100%"
                      />
                    </el-form-item>
                    <el-form-item label="最大深度">
                      <el-input-number
                        v-model="trainForm.hyperparams.max_depth as number"
                        :min="2" :max="20" :step="1"
                        style="width:100%"
                      />
                    </el-form-item>
                  </el-collapse-item>
                </el-collapse>

                <el-form-item style="margin-top:12px">
                  <el-button
                    type="primary"
                    style="width:100%"
                    :loading="trainSubmitting"
                    @click="handleSubmitTrain"
                  >
                    {{ trainSubmitting ? '训练中...' : '开始训练' }}
                  </el-button>
                </el-form-item>
              </el-form>
            </el-card>
          </el-col>

          <el-col :span="14">
            <!-- Training Progress -->
            <el-card shadow="never" style="margin-bottom:16px" v-if="researchStore.currentTask">
              <template #header><span class="card-title">训练状态</span></template>
              <div class="task-status">
                <div class="task-row">
                  <span class="task-label">Task ID:</span>
                  <el-tag size="small">{{ researchStore.currentTask.task_id }}</el-tag>
                </div>
                <div class="task-row">
                  <span class="task-label">状态:</span>
                  <el-tag :type="taskTagType(researchStore.currentTask.status)" size="small">
                    {{ taskStatusLabel(researchStore.currentTask.status) }}
                  </el-tag>
                </div>
                <div v-if="researchStore.currentTask.status === 'running' || researchStore.currentTask.status === 'pending'">
                  <el-progress :percentage="trainProgress" :striped="true" :striped-flow="true" :duration="8" />
                </div>
                <div v-if="researchStore.currentTask.metrics && researchStore.currentTask.status === 'completed'">
                  <el-divider>训练指标</el-divider>
                  <el-descriptions :column="2" size="small" border>
                    <el-descriptions-item
                      v-for="(val, key) in researchStore.currentTask.metrics"
                      :key="key"
                      :label="String(key)"
                    >
                      {{ typeof val === 'number' ? val.toFixed(4) : val }}
                    </el-descriptions-item>
                  </el-descriptions>
                </div>
              </div>
            </el-card>

            <!-- Experiments Table -->
            <el-card shadow="never">
              <template #header>
                <div class="card-header-row">
                  <span class="card-title">实验记录</span>
                  <el-button size="small" @click="researchStore.loadExperiments()">刷新</el-button>
                </div>
              </template>
              <ExperimentTable :experiments="researchStore.experiments" />
            </el-card>
          </el-col>
        </el-row>
      </el-tab-pane>

      <!-- Tab 3: Auto-Research -->
      <el-tab-pane label="Auto-Research" name="auto">
        <el-row :gutter="16">
          <el-col :span="10">
            <el-card shadow="never">
              <template #header><span class="card-title">Auto-Research 配置</span></template>
              <el-form :model="autoForm" label-width="110px" size="small">
                <el-form-item label="实验名称">
                  <el-input
                    v-model="autoForm.experiment_name"
                    placeholder="如: auto_research_run1"
                  />
                </el-form-item>
                <el-form-item label="股票池">
                  <el-select v-model="autoForm.universePreset" style="width:100%">
                    <el-option label="沪深300" value="CSI300" />
                    <el-option label="中证500" value="CSI500" />
                    <el-option label="中证1000" value="CSI1000" />
                  </el-select>
                </el-form-item>
                <el-form-item label="日期区间">
                  <el-date-picker
                    v-model="autoForm.dateRange"
                    type="daterange"
                    range-separator="~"
                    start-placeholder="开始"
                    end-placeholder="结束"
                    value-format="YYYY-MM-DD"
                    style="width:100%"
                  />
                </el-form-item>
                <el-form-item label="模型类型">
                  <el-checkbox-group v-model="autoForm.model_types">
                    <el-checkbox label="lightgbm">LightGBM</el-checkbox>
                    <el-checkbox label="xgboost">XGBoost</el-checkbox>
                    <el-checkbox label="lstm">LSTM</el-checkbox>
                  </el-checkbox-group>
                </el-form-item>
                <el-form-item label="自动因子筛选">
                  <el-switch v-model="autoForm.auto_factor_selection" />
                </el-form-item>
                <el-form-item>
                  <el-button
                    type="primary"
                    style="width:100%"
                    :loading="autoSubmitting"
                    :disabled="autoForm.model_types.length === 0"
                    @click="handleStartAutoResearch"
                  >
                    {{ autoSubmitting ? 'Auto-Research 运行中...' : '开始 Auto-Research' }}
                  </el-button>
                </el-form-item>
              </el-form>
            </el-card>
          </el-col>

          <el-col :span="14">
            <el-card shadow="never">
              <template #header><span class="card-title">运行状态</span></template>
              <div v-if="researchStore.autoResearchTask">
                <div class="task-row" style="margin-bottom:8px">
                  <span class="task-label">状态:</span>
                  <el-tag :type="autoStatusTagType(researchStore.autoResearchTask.status)" size="small">
                    {{ autoStatusLabel(researchStore.autoResearchTask.status) }}
                  </el-tag>
                </div>
                <el-progress
                  :percentage="researchStore.autoResearchTask.progress"
                  :status="researchStore.autoResearchTask.status === 'failed' ? 'exception' :
                           researchStore.autoResearchTask.status === 'completed' ? 'success' : undefined"
                  :striped="researchStore.autoResearchTask.status === 'running'"
                  :striped-flow="researchStore.autoResearchTask.status === 'running'"
                  :duration="10"
                  style="margin-bottom:12px"
                />
                <div class="task-message">{{ researchStore.autoResearchTask.message }}</div>

                <!-- Results after completion -->
                <template v-if="researchStore.autoResearchTask.status === 'completed'">
                  <el-divider>最佳实验</el-divider>
                  <el-tag type="success" v-if="researchStore.autoResearchTask.best_experiment_id">
                    实验 ID: {{ researchStore.autoResearchTask.best_experiment_id }}
                  </el-tag>
                  <div v-if="researchStore.autoResearchTask.results" style="margin-top:12px">
                    <el-descriptions :column="2" size="small" border>
                      <el-descriptions-item
                        v-for="(val, key) in researchStore.autoResearchTask.results"
                        :key="key"
                        :label="String(key)"
                      >
                        {{ String(val) }}
                      </el-descriptions-item>
                    </el-descriptions>
                  </div>
                </template>
              </div>
              <el-empty v-else description="点击「开始 Auto-Research」启动" />
            </el-card>
          </el-col>
        </el-row>
      </el-tab-pane>

      <!-- Tab 4: Experiment Comparison -->
      <el-tab-pane label="实验对比" name="compare">
        <el-row :gutter="16">
          <el-col :span="14">
            <el-card shadow="never">
              <template #header>
                <div class="card-header-row">
                  <span class="card-title">选择实验</span>
                  <div style="display:flex;gap:8px">
                    <el-button size="small" @click="researchStore.loadExperiments()">刷新</el-button>
                    <el-button
                      type="primary"
                      size="small"
                      :disabled="compareSelected.length < 2"
                      :loading="comparing"
                      @click="handleCompare"
                    >
                      对比选中 ({{ compareSelected.length }})
                    </el-button>
                  </div>
                </div>
              </template>
              <ExperimentTable
                :experiments="researchStore.experiments"
                :selectable="true"
                @select="compareSelected = $event"
              />
            </el-card>
          </el-col>

          <el-col :span="10">
            <!-- Comparison Results -->
            <template v-if="researchStore.comparisonResult">
              <el-card shadow="never" style="margin-bottom:16px">
                <template #header><span class="card-title">指标对比</span></template>
                <el-table
                  :data="comparisonTableData"
                  size="small"
                  stripe
                  border
                >
                  <el-table-column prop="metric" label="指标" width="100" />
                  <el-table-column
                    v-for="exp in researchStore.comparisonResult.experiments"
                    :key="exp.experiment_id"
                    :label="exp.name"
                    min-width="100"
                  >
                    <template #default="{ row }">
                      {{ row[exp.experiment_id] ?? '--' }}
                    </template>
                  </el-table-column>
                </el-table>
              </el-card>

              <el-card shadow="never">
                <template #header><span class="card-title">雷达图对比</span></template>
                <MetricsRadarChart
                  :experiments="researchStore.comparisonResult.experiments"
                  :height="320"
                />
              </el-card>
            </template>
            <el-empty v-else description="选择 2 个以上实验后点击「对比选中」" />
          </el-col>
        </el-row>
      </el-tab-pane>
      <!-- Tab 5: Factor Validation -->
      <el-tab-pane label="因子验证" name="validation">
        <el-row :gutter="16">
          <!-- Submit Form -->
          <el-col :span="10">
            <el-card shadow="never">
              <template #header><span class="card-title">验证配置</span></template>
              <el-form :model="validationForm" label-width="90px" size="small">
                <el-form-item label="验证对象">
                  <el-radio-group v-model="validationForm.mode">
                    <el-radio value="factor">因子</el-radio>
                    <el-radio value="experiment">ML实验</el-radio>
                  </el-radio-group>
                </el-form-item>
                <el-form-item v-if="validationForm.mode === 'factor'" label="选择因子">
                  <el-select
                    v-model="validationForm.factor_name"
                    placeholder="请选择因子"
                    style="width:100%"
                    clearable
                  >
                    <el-option
                      v-for="f in researchStore.factors"
                      :key="f.name"
                      :label="f.name"
                      :value="f.name"
                    />
                  </el-select>
                </el-form-item>
                <el-form-item v-else label="选择实验">
                  <el-select
                    v-model="validationForm.experiment_id"
                    placeholder="请选择实验"
                    style="width:100%"
                    clearable
                  >
                    <el-option
                      v-for="exp in researchStore.experiments"
                      :key="exp.experiment_id"
                      :label="exp.name"
                      :value="exp.experiment_id"
                    />
                  </el-select>
                </el-form-item>
                <el-form-item label="股票池">
                  <el-input
                    v-model="validationForm.universeText"
                    placeholder="逗号分隔，如 600519,000001,000858"
                    type="textarea"
                    :rows="2"
                  />
                </el-form-item>
                <el-form-item label="日期范围">
                  <el-date-picker
                    v-model="validationForm.dateRange"
                    type="daterange"
                    range-separator="~"
                    start-placeholder="开始"
                    end-placeholder="结束"
                    value-format="YYYY-MM-DD"
                    style="width:100%"
                  />
                </el-form-item>
                <el-form-item label="预测天数">
                  <el-input-number
                    v-model="validationForm.forward_days"
                    :min="1"
                    :max="60"
                    :step="1"
                    style="width:100%"
                  />
                </el-form-item>
                <el-form-item>
                  <el-button
                    type="primary"
                    style="width:100%"
                    :loading="validationSubmitting"
                    @click="handleStartValidation"
                  >
                    {{ validationSubmitting ? '验证中...' : '开始验证' }}
                  </el-button>
                </el-form-item>
              </el-form>
            </el-card>

            <!-- History reports list -->
            <el-card shadow="never" style="margin-top:16px" v-if="validationStore.reports.length > 0">
              <template #header><span class="card-title">历史验证报告</span></template>
              <el-table :data="validationStore.reports" size="small" stripe>
                <el-table-column label="因子/实验" show-overflow-tooltip>
                  <template #default="{ row }">
                    {{ row.factor_name || row.experiment_id || '--' }}
                  </template>
                </el-table-column>
                <el-table-column label="日期范围" width="160">
                  <template #default="{ row }">
                    {{ row.start_date }} ~ {{ row.end_date }}
                  </template>
                </el-table-column>
                <el-table-column label="综合评级" width="90">
                  <template #default="{ row }">
                    <el-tag :type="verdictTagType(row.overall_verdict)" size="small">
                      {{ row.overall_verdict }}
                    </el-tag>
                  </template>
                </el-table-column>
                <el-table-column label="操作" width="60">
                  <template #default="{ row }">
                    <el-button
                      link
                      size="small"
                      type="primary"
                      @click="handleViewReport(row.report_id)"
                    >
                      查看
                    </el-button>
                  </template>
                </el-table-column>
              </el-table>
            </el-card>
          </el-col>

          <!-- Results Panel -->
          <el-col :span="14">
            <!-- Polling progress -->
            <el-card
              shadow="never"
              style="margin-bottom:16px"
              v-if="validationStore.currentTask && validationStore.currentTask.status !== 'completed'"
            >
              <template #header><span class="card-title">验证进行中</span></template>
              <div style="padding:8px 0">
                <el-progress
                  :percentage="validationProgress"
                  :striped="true"
                  :striped-flow="true"
                  :duration="8"
                  style="margin-bottom:12px"
                />
                <div style="font-size:13px;color:var(--el-text-color-secondary)">
                  Task ID: {{ validationStore.currentTask.task_id }}
                </div>
              </div>
            </el-card>

            <!-- Validation Result -->
            <template v-if="validationStore.currentReport">
              <!-- Overall verdict banner -->
              <el-card shadow="never" style="margin-bottom:16px">
                <div style="display:flex;align-items:center;gap:16px;padding:8px 0">
                  <span style="font-size:15px;font-weight:600;">综合评级：</span>
                  <el-tag
                    :type="verdictTagType(validationStore.currentReport.overall_verdict)"
                    size="large"
                    style="font-size:16px;padding:0 20px;height:36px;line-height:34px"
                  >
                    {{ validationStore.currentReport.overall_verdict.toUpperCase() }}
                  </el-tag>
                  <span style="font-size:13px;color:var(--el-text-color-secondary)">
                    {{ validationStore.currentReport.factor_name || validationStore.currentReport.experiment_id }}
                    &nbsp;|&nbsp;
                    {{ validationStore.currentReport.start_date }} ~ {{ validationStore.currentReport.end_date }}
                  </span>
                </div>
              </el-card>

              <!-- Sub-tabs -->
              <el-card shadow="never">
                <el-tabs v-model="validationSubTab" type="card">
                  <!-- IC Analysis -->
                  <el-tab-pane label="IC分析" name="ic">
                    <div v-loading="false">
                      <!-- Metric cards -->
                      <el-row :gutter="12" style="margin-bottom:16px">
                        <el-col :span="6">
                          <div class="metric-card">
                            <div class="metric-label">IC均值</div>
                            <div class="metric-value" :class="validationStore.currentReport.ic_report.ic_mean >= 0 ? 'text-green' : 'text-red'">
                              {{ validationStore.currentReport.ic_report.ic_mean.toFixed(4) }}
                            </div>
                          </div>
                        </el-col>
                        <el-col :span="6">
                          <div class="metric-card">
                            <div class="metric-label">ICIR</div>
                            <div class="metric-value" :class="validationStore.currentReport.ic_report.icir >= 0 ? 'text-green' : 'text-red'">
                              {{ validationStore.currentReport.ic_report.icir.toFixed(4) }}
                            </div>
                          </div>
                        </el-col>
                        <el-col :span="6">
                          <div class="metric-card">
                            <div class="metric-label">正IC占比</div>
                            <div class="metric-value">
                              {{ (validationStore.currentReport.ic_report.positive_ratio * 100).toFixed(1) }}%
                            </div>
                          </div>
                        </el-col>
                        <el-col :span="6">
                          <div class="metric-card">
                            <div class="metric-label">p值</div>
                            <div class="metric-value">
                              {{ validationStore.currentReport.ic_report.p_value.toFixed(4) }}
                            </div>
                          </div>
                        </el-col>
                      </el-row>

                      <!-- IC time series chart -->
                      <v-chart
                        :option="icChartOption"
                        style="height:260px;width:100%"
                        autoresize
                      />

                      <div style="margin-top:8px;text-align:right">
                        IC评级：
                        <el-tag :type="verdictTagType(validationStore.currentReport.ic_report.verdict)" size="small">
                          {{ validationStore.currentReport.ic_report.verdict }}
                        </el-tag>
                      </div>
                    </div>
                  </el-tab-pane>

                  <!-- Quintile Backtest -->
                  <el-tab-pane label="分层回测" name="quintile">
                    <!-- Group returns bar chart -->
                    <v-chart
                      :option="groupReturnChartOption"
                      style="height:220px;width:100%;margin-bottom:16px"
                      autoresize
                    />
                    <!-- NAV curves -->
                    <v-chart
                      :option="navChartOption"
                      style="height:260px;width:100%"
                      autoresize
                    />
                    <!-- Metrics row -->
                    <el-row :gutter="12" style="margin-top:12px">
                      <el-col :span="8">
                        <div class="metric-card">
                          <div class="metric-label">多空价差收益</div>
                          <div class="metric-value" :class="validationStore.currentReport.quintile_result.spread_return >= 0 ? 'text-green' : 'text-red'">
                            {{ (validationStore.currentReport.quintile_result.spread_return * 100).toFixed(2) }}%
                          </div>
                        </div>
                      </el-col>
                      <el-col :span="8">
                        <div class="metric-card">
                          <div class="metric-label">多空Sharpe</div>
                          <div class="metric-value">
                            {{ validationStore.currentReport.quintile_result.long_short_sharpe.toFixed(3) }}
                          </div>
                        </div>
                      </el-col>
                      <el-col :span="8">
                        <div class="metric-card">
                          <div class="metric-label">单调性评分</div>
                          <div class="metric-value">
                            {{ validationStore.currentReport.quintile_result.monotonicity_score.toFixed(3) }}
                          </div>
                        </div>
                      </el-col>
                    </el-row>
                    <div style="margin-top:8px;text-align:right">
                      分层评级：
                      <el-tag :type="verdictTagType(validationStore.currentReport.quintile_result.verdict)" size="small">
                        {{ validationStore.currentReport.quintile_result.verdict }}
                      </el-tag>
                    </div>
                  </el-tab-pane>

                  <!-- Benchmark Comparison -->
                  <el-tab-pane label="基准对比" name="benchmark">
                    <!-- Metric cards -->
                    <el-row :gutter="12" style="margin-bottom:16px">
                      <el-col :span="6">
                        <div class="metric-card">
                          <div class="metric-label">超额年化</div>
                          <div class="metric-value" :class="validationStore.currentReport.benchmark_report.annualized_excess_return >= 0 ? 'text-green' : 'text-red'">
                            {{ (validationStore.currentReport.benchmark_report.annualized_excess_return * 100).toFixed(2) }}%
                          </div>
                        </div>
                      </el-col>
                      <el-col :span="6">
                        <div class="metric-card">
                          <div class="metric-label">IR</div>
                          <div class="metric-value">
                            {{ validationStore.currentReport.benchmark_report.information_ratio.toFixed(3) }}
                          </div>
                        </div>
                      </el-col>
                      <el-col :span="6">
                        <div class="metric-card">
                          <div class="metric-label">Beta</div>
                          <div class="metric-value">
                            {{ validationStore.currentReport.benchmark_report.beta.toFixed(3) }}
                          </div>
                        </div>
                      </el-col>
                      <el-col :span="6">
                        <div class="metric-card">
                          <div class="metric-label">Alpha</div>
                          <div class="metric-value" :class="validationStore.currentReport.benchmark_report.alpha >= 0 ? 'text-green' : 'text-red'">
                            {{ (validationStore.currentReport.benchmark_report.alpha * 100).toFixed(2) }}%
                          </div>
                        </div>
                      </el-col>
                    </el-row>
                    <!-- Cumulative excess return chart -->
                    <v-chart
                      :option="excessReturnChartOption"
                      style="height:260px;width:100%"
                      autoresize
                    />
                    <div style="margin-top:8px;text-align:right">
                      基准对比评级：
                      <el-tag :type="verdictTagType(validationStore.currentReport.benchmark_report.verdict)" size="small">
                        {{ validationStore.currentReport.benchmark_report.verdict }}
                      </el-tag>
                    </div>
                  </el-tab-pane>
                </el-tabs>
              </el-card>
            </template>
            <el-empty v-else-if="!validationStore.currentTask" description="配置验证参数后点击「开始验证」" />
          </el-col>
        </el-row>
      </el-tab-pane>
    </el-tabs>

    <!-- Factor Selection Dialog -->
    <el-dialog
      v-model="showFactorSelectDialog"
      title="选择训练因子"
      width="600px"
    >
      <FactorTable
        :factors="researchStore.factors"
        :selectable="true"
        @select="dialogSelectedFactors = $event"
      />
      <template #footer>
        <el-button @click="showFactorSelectDialog = false">取消</el-button>
        <el-button
          type="primary"
          @click="confirmFactorSelect"
          :disabled="dialogSelectedFactors.length === 0"
        >
          确认 ({{ dialogSelectedFactors.length }} 个)
        </el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted, onUnmounted } from 'vue'
import { ElMessage } from 'element-plus'
import { use } from 'echarts/core'
import { CanvasRenderer } from 'echarts/renderers'
import { LineChart, BarChart } from 'echarts/charts'
import {
  GridComponent,
  TooltipComponent,
  LegendComponent,
  MarkLineComponent,
  VisualMapComponent,
} from 'echarts/components'
import VChart from 'vue-echarts'
import { useResearchStore } from '@/stores/research'
import { useValidationStore } from '@/stores/validation'
import type { FactorOut, ExperimentRecord, ModelType, ExperimentStatus, ValidationVerdict } from '@/types'
import FactorTable from '@/components/research/FactorTable.vue'
import ExperimentTable from '@/components/research/ExperimentTable.vue'
import MetricsRadarChart from '@/components/charts/MetricsRadarChart.vue'

use([
  CanvasRenderer,
  LineChart,
  BarChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  MarkLineComponent,
  VisualMapComponent,
])

const researchStore = useResearchStore()
const validationStore = useValidationStore()

const activeTab = ref('factors')

// Factor tab state
const factorCategoryFilter = ref<string | undefined>(undefined)
const selectedFactors = ref<FactorOut[]>([])
const computingIC = ref(false)

const icForm = ref({
  universePreset: 'CSI300',
  dateRange: ['2022-01-01', '2023-12-31'] as [string, string],
})

// Train tab state
const trainSubmitting = ref(false)
const trainProgress = ref(10)
const showFactorSelectDialog = ref(false)
const dialogSelectedFactors = ref<FactorOut[]>([])

const trainForm = ref({
  experiment_name: '',
  model_type: 'lightgbm' as ModelType,
  universePreset: 'CSI300',
  dateRange: ['2020-01-01', '2023-12-31'] as [string, string],
  factor_names: [] as string[],
  hyperparams: {
    learning_rate: 0.05,
    n_estimators: 200,
    max_depth: 6,
  } as Record<string, unknown>,
})

// Auto-Research tab state
const autoSubmitting = ref(false)

const autoForm = ref({
  experiment_name: '',
  universePreset: 'CSI300',
  dateRange: ['2020-01-01', '2023-12-31'] as [string, string],
  model_types: ['lightgbm'] as ModelType[],
  auto_factor_selection: true,
})

// Compare tab state
const compareSelected = ref<ExperimentRecord[]>([])
const comparing = ref(false)

const UNIVERSE_MAP: Record<string, string[]> = {
  CSI300: ['000300.SH'],
  CSI500: ['000905.SH'],
  CSI1000: ['000852.SH'],
}

function getUniverse(preset: string): string[] {
  return UNIVERSE_MAP[preset] ?? [preset]
}

async function loadFactors() {
  await researchStore.loadFactors(factorCategoryFilter.value)
}

async function onFactorCategoryChange() {
  await loadFactors()
}

async function handleComputeIC() {
  if (selectedFactors.value.length === 0) {
    ElMessage.warning('请先选择因子')
    return
  }
  computingIC.value = true
  try {
    await researchStore.computeIC({
      factor_names: selectedFactors.value.map((f) => f.name),
      universe: getUniverse(icForm.value.universePreset),
      start_date: icForm.value.dateRange[0],
      end_date: icForm.value.dateRange[1],
    })
    ElMessage.success('IC 计算完成')
  } catch (err) {
    ElMessage.error((err instanceof Error ? err.message : 'IC 计算失败'))
  } finally {
    computingIC.value = false
  }
}

function confirmFactorSelect() {
  trainForm.value.factor_names = dialogSelectedFactors.value.map((f) => f.name)
  showFactorSelectDialog.value = false
}

async function handleSubmitTrain() {
  if (!trainForm.value.experiment_name) {
    ElMessage.warning('请输入实验名称')
    return
  }
  if (trainForm.value.factor_names.length === 0) {
    ElMessage.warning('请选择训练因子')
    return
  }
  trainSubmitting.value = true
  trainProgress.value = 5
  try {
    const taskId = await researchStore.submitTrain({
      model_type: trainForm.value.model_type,
      factor_names: trainForm.value.factor_names,
      universe: getUniverse(trainForm.value.universePreset),
      start_date: trainForm.value.dateRange[0],
      end_date: trainForm.value.dateRange[1],
      hyperparams: trainForm.value.hyperparams,
      experiment_name: trainForm.value.experiment_name,
    })
    ElMessage.info('训练任务已提交')
    const progressTimer = setInterval(() => {
      if (trainProgress.value < 85) trainProgress.value += 8
      else clearInterval(progressTimer)
    }, 3000)
    researchStore.pollTrainTask(taskId, (task) => {
      trainSubmitting.value = false
      clearInterval(progressTimer)
      if (task.status === 'completed') {
        trainProgress.value = 100
        researchStore.loadExperiments()
        ElMessage.success('模型训练完成！')
      } else {
        ElMessage.error('训练失败')
      }
    })
  } catch (err) {
    trainSubmitting.value = false
    ElMessage.error((err instanceof Error ? err.message : '提交训练失败'))
  }
}

async function handleStartAutoResearch() {
  if (!autoForm.value.experiment_name) {
    ElMessage.warning('请输入实验名称')
    return
  }
  autoSubmitting.value = true
  try {
    const taskId = await researchStore.startAutoResearch({
      experiment_name: autoForm.value.experiment_name,
      universe: getUniverse(autoForm.value.universePreset),
      start_date: autoForm.value.dateRange[0],
      end_date: autoForm.value.dateRange[1],
      model_types: autoForm.value.model_types,
      auto_factor_selection: autoForm.value.auto_factor_selection,
    })
    ElMessage.info('Auto-Research 已启动')
    researchStore.pollAutoResearch(taskId, (status) => {
      autoSubmitting.value = false
      if (status.status === 'completed') {
        researchStore.loadExperiments()
        ElMessage.success('Auto-Research 完成！')
      } else {
        ElMessage.error(`Auto-Research 失败: ${status.message}`)
      }
    })
  } catch (err) {
    autoSubmitting.value = false
    ElMessage.error((err instanceof Error ? err.message : '启动 Auto-Research 失败'))
  }
}

async function handleCompare() {
  if (compareSelected.value.length < 2) {
    ElMessage.warning('请至少选择 2 个实验')
    return
  }
  comparing.value = true
  try {
    await researchStore.runCompareExperiments(
      compareSelected.value.map((e) => e.experiment_id)
    )
  } catch (err) {
    ElMessage.error((err instanceof Error ? err.message : '对比失败'))
  } finally {
    comparing.value = false
  }
}

const comparisonTableData = computed(() => {
  const result = researchStore.comparisonResult
  if (!result) return []
  const metrics = ['ic', 'icir', 'sharpe_ratio', 'max_drawdown', 'annual_return']
  return metrics.map((m) => {
    const row: Record<string, string | number> = { metric: m }
    for (const exp of result.experiments) {
      const v = exp.metrics?.[m]
      row[exp.experiment_id] = v != null ? v.toFixed(4) : '--'
    }
    return row
  })
})

function taskTagType(status: ExperimentStatus): '' | 'success' | 'info' | 'warning' | 'danger' {
  const map: Record<ExperimentStatus, '' | 'success' | 'info' | 'warning' | 'danger'> = {
    pending: 'info',
    running: 'warning',
    completed: 'success',
    failed: 'danger',
  }
  return map[status] ?? 'info'
}

function taskStatusLabel(status: ExperimentStatus): string {
  const map: Record<ExperimentStatus, string> = {
    pending: '等待中',
    running: '训练中',
    completed: '已完成',
    failed: '失败',
  }
  return map[status] ?? status
}

function autoStatusTagType(status: string): '' | 'success' | 'info' | 'warning' | 'danger' {
  const map: Record<string, '' | 'success' | 'info' | 'warning' | 'danger'> = {
    pending: 'info',
    running: 'warning',
    completed: 'success',
    failed: 'danger',
  }
  return map[status] ?? 'info'
}

function autoStatusLabel(status: string): string {
  const map: Record<string, string> = {
    pending: '等待中',
    running: '运行中',
    completed: '已完成',
    failed: '失败',
  }
  return map[status] ?? status
}

// ─── Validation Tab ───────────────────────────────────────────────────────────

const validationSubTab = ref('ic')
const validationSubmitting = ref(false)
const validationProgress = ref(10)

const validationForm = ref({
  mode: 'factor' as 'factor' | 'experiment',
  factor_name: undefined as string | undefined,
  experiment_id: undefined as string | undefined,
  universeText: '600519,000001,000858',
  dateRange: ['2022-01-01', '2023-12-31'] as [string, string],
  forward_days: 5,
})

function verdictTagType(verdict: ValidationVerdict): '' | 'success' | 'warning' | 'danger' {
  const map: Record<ValidationVerdict, '' | 'success' | 'warning' | 'danger'> = {
    strong: 'success',
    moderate: 'warning',
    weak: '',
    invalid: 'danger',
  }
  return map[verdict]
}

async function handleStartValidation() {
  if (validationForm.value.mode === 'factor' && !validationForm.value.factor_name) {
    ElMessage.warning('请选择因子')
    return
  }
  if (validationForm.value.mode === 'experiment' && !validationForm.value.experiment_id) {
    ElMessage.warning('请选择实验')
    return
  }
  if (!validationForm.value.dateRange || !validationForm.value.dateRange[0]) {
    ElMessage.warning('请选择日期范围')
    return
  }
  const universe = validationForm.value.universeText
    .split(',')
    .map((s) => s.trim())
    .filter((s) => s.length > 0)
  if (universe.length === 0) {
    ElMessage.warning('请输入股票池')
    return
  }
  validationSubmitting.value = true
  validationProgress.value = 5
  const progressTimer = setInterval(() => {
    if (validationProgress.value < 85) validationProgress.value += 8
    else clearInterval(progressTimer)
  }, 3000)
  try {
    await validationStore.submitValidation(
      {
        factor_name:
          validationForm.value.mode === 'factor' ? validationForm.value.factor_name : undefined,
        experiment_id:
          validationForm.value.mode === 'experiment'
            ? validationForm.value.experiment_id
            : undefined,
        universe,
        start_date: validationForm.value.dateRange[0],
        end_date: validationForm.value.dateRange[1],
        forward_days: validationForm.value.forward_days,
      },
      () => {
        validationSubmitting.value = false
        clearInterval(progressTimer)
        validationProgress.value = 100
        validationStore.loadReports()
        ElMessage.success('验证完成！')
      },
    )
    ElMessage.info('验证任务已提交，正在后台运行...')
  } catch (err) {
    validationSubmitting.value = false
    clearInterval(progressTimer)
    ElMessage.error(err instanceof Error ? err.message : '提交验证失败')
  }
}

async function handleViewReport(reportId: string) {
  try {
    await validationStore.loadReport(reportId)
  } catch {
    ElMessage.error('加载报告失败')
  }
}

// ECharts: IC time series
const icChartOption = computed(() => {
  const report = validationStore.currentReport
  if (!report) return {}
  const series = report.ic_report.ic_series
  return {
    tooltip: { trigger: 'axis' },
    grid: { left: 50, right: 20, top: 20, bottom: 40 },
    xAxis: {
      type: 'category',
      data: series.map((d) => d.date),
      axisLabel: { rotate: 30, fontSize: 10 },
    },
    yAxis: { type: 'value', name: 'IC' },
    series: [
      {
        name: 'IC',
        type: 'line',
        data: series.map((d) => d.ic),
        smooth: true,
        lineStyle: { width: 1.5 },
        areaStyle: { opacity: 0.1 },
        markLine: {
          silent: true,
          lineStyle: { type: 'dashed', color: '#999' },
          data: [{ yAxis: 0 }],
        },
      },
    ],
  }
})

// ECharts: Group annualized return bar chart
const GROUP_COLORS = ['#27ae60', '#2ecc71', '#f1c40f', '#e67e22', '#e74c3c']

const groupReturnChartOption = computed(() => {
  const report = validationStore.currentReport
  if (!report) return {}
  const groups = report.quintile_result.groups
  const returns = groups.map((g) => +(g.annualized_return * 100).toFixed(2))
  return {
    tooltip: { trigger: 'axis', formatter: '{b}: {c}%' },
    grid: { left: 50, right: 20, top: 20, bottom: 30 },
    xAxis: {
      type: 'category',
      data: groups.map((g) => `第${g.group}组`),
    },
    yAxis: { type: 'value', name: '年化收益(%)', axisLabel: { formatter: '{value}%' } },
    series: [
      {
        name: '年化收益',
        type: 'bar',
        data: returns.map((v, i) => ({
          value: v,
          itemStyle: { color: GROUP_COLORS[i] ?? '#409EFF' },
        })),
      },
    ],
  }
})

// ECharts: Group NAV curves
const navChartOption = computed(() => {
  const report = validationStore.currentReport
  if (!report) return {}
  const groups = report.quintile_result.groups
  if (groups.length === 0) return {}
  const dates = groups[0].nav_series.map((d) => d.date)
  return {
    tooltip: { trigger: 'axis' },
    legend: { data: groups.map((g) => `第${g.group}组`), bottom: 0, type: 'scroll' },
    grid: { left: 50, right: 20, top: 20, bottom: 50 },
    xAxis: {
      type: 'category',
      data: dates,
      axisLabel: { rotate: 30, fontSize: 10 },
    },
    yAxis: { type: 'value', name: 'NAV' },
    series: groups.map((g, i) => ({
      name: `第${g.group}组`,
      type: 'line',
      data: g.nav_series.map((d) => d.nav),
      smooth: true,
      lineStyle: { color: GROUP_COLORS[i], width: 1.5 },
      itemStyle: { color: GROUP_COLORS[i] },
    })),
  }
})

// ECharts: Cumulative excess return
const excessReturnChartOption = computed(() => {
  const report = validationStore.currentReport
  if (!report) return {}
  const series = report.benchmark_report.excess_return_series
  const values = series.map((d) => +(d.cum_excess * 100).toFixed(2))
  return {
    tooltip: { trigger: 'axis', formatter: '{b}: {c}%' },
    grid: { left: 55, right: 20, top: 20, bottom: 40 },
    xAxis: {
      type: 'category',
      data: series.map((d) => d.date),
      axisLabel: { rotate: 30, fontSize: 10 },
    },
    yAxis: { type: 'value', name: '累计超额(%)', axisLabel: { formatter: '{value}%' } },
    visualMap: [
      {
        show: false,
        type: 'piecewise',
        seriesIndex: 0,
        dimension: 1,
        pieces: [
          { gte: 0, color: '#27ae60' },
          { lt: 0, color: '#e74c3c' },
        ],
      },
    ],
    series: [
      {
        name: '累计超额收益',
        type: 'line',
        data: values,
        smooth: true,
        lineStyle: { width: 1.5 },
        areaStyle: { opacity: 0.2 },
        markLine: {
          silent: true,
          lineStyle: { type: 'dashed', color: '#999' },
          data: [{ yAxis: 0 }],
        },
      },
    ],
  }
})

onMounted(async () => {
  await researchStore.loadFactors()
  await researchStore.loadExperiments()
  await validationStore.loadReports()
})

onUnmounted(() => {
  researchStore.stopPolling()
  validationStore.stopPolling()
})
</script>

<style scoped>
.research-page {
  padding: 16px;
}
.card-title {
  font-weight: 600;
  font-size: 15px;
}
.card-header-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.task-status {
  padding: 8px 0;
}
.task-row {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
}
.task-label {
  font-size: 13px;
  color: var(--el-text-color-secondary);
  min-width: 70px;
}
.task-message {
  font-size: 13px;
  color: var(--el-text-color-secondary);
  padding: 8px 0;
}
.text-green { color: #67c23a; }
.text-red   { color: #f56c6c; }
.metric-card {
  background: var(--el-fill-color-light);
  border-radius: 6px;
  padding: 10px 12px;
  text-align: center;
}
.metric-label {
  font-size: 12px;
  color: var(--el-text-color-secondary);
  margin-bottom: 4px;
}
.metric-value {
  font-size: 18px;
  font-weight: 600;
}
</style>
