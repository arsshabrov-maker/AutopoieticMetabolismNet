import copy
import time
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

t0 = time.time()
torch.manual_seed(42)
np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Running 6-Agent 3-Phase Autopoietic Metabolism on: {device}')


class PlasticMetabolicNet(nn.Module):

  def __init__(self, in_dim, out_dim, width=24, n_micro_blocks=4):
    super().__init__()
    self.width = width
    self.n_blocks = n_micro_blocks

    self.in_proj = nn.Linear(in_dim, width)
    self.w1 = nn.Linear(width, width)
    self.w2 = nn.Linear(width, width)
    self.skip_1_to_3 = nn.Linear(width, width, bias=False)
    nn.init.normal_(self.skip_1_to_3.weight, mean=0.0, std=1e-3)
    self.head = nn.Linear(width, out_dim)

    self.micro_blocks_1 = nn.ModuleList()
    self.micro_blocks_2 = nn.ModuleList()
    for _ in range(n_micro_blocks):
      b1 = nn.Sequential(nn.Linear(width, 4), nn.GELU(), nn.Linear(4, width))
      nn.init.zeros_(b1[-1].weight)
      nn.init.zeros_(b1[-1].bias)
      self.micro_blocks_1.append(b1)

      b2 = nn.Sequential(nn.Linear(width, 4), nn.GELU(), nn.Linear(4, width))
      nn.init.zeros_(b2[-1].weight)
      nn.init.zeros_(b2[-1].bias)
      self.micro_blocks_2.append(b2)

    init_node_m1 = torch.zeros(width)
    init_node_m1[:16] = 1.0
    init_node_m2 = torch.zeros(width)
    init_node_m2[:16] = 1.0

    self.register_buffer('node_mask_1', init_node_m1)
    self.register_buffer('node_mask_2', init_node_m2)
    self.register_buffer('block_mask_1', torch.zeros(n_micro_blocks))
    self.register_buffer('block_mask_2', torch.zeros(n_micro_blocks))
    self.register_buffer('edge_mask_1', torch.ones(width, width))
    self.register_buffer('edge_mask_2', torch.ones(width, width))
    self.register_buffer('skip_edge_mask', torch.zeros(width, width))

  def forward(self, x, return_stats=False):
    h0 = F.gelu(self.in_proj(x))

    z1 = F.linear(h0, self.w1.weight * self.edge_mask_1, self.w1.bias)
    for b_idx, block in enumerate(self.micro_blocks_1):
      if self.block_mask_1[b_idx] > 0.5:
        z1 = z1 + block(h0)
    h1 = F.gelu(z1) * self.node_mask_1.unsqueeze(0)

    z2 = F.linear(h1, self.w2.weight * self.edge_mask_2, self.w2.bias)
    z2 = z2 + F.linear(h0, self.skip_1_to_3.weight * self.skip_edge_mask)
    for b_idx, block in enumerate(self.micro_blocks_2):
      if self.block_mask_2[b_idx] > 0.5:
        z2 = z2 + block(h1)
    h2 = F.gelu(z2) * self.node_mask_2.unsqueeze(0)

    logits = self.head(h2)

    if return_stats:
      stats = {
          'h0_mean': h0.abs().mean(dim=0).detach(),
          'h1_mean': h1.abs().mean(dim=0).detach(),
          'h2_mean': h2.abs().mean(dim=0).detach(),
          'in_flow_1': z1.abs().mean(dim=0).detach(),
          'in_flow_2': z2.abs().mean(dim=0).detach(),
          'block_act_1': torch.stack(
              [b(h0).abs().mean().detach() + 0.05 for b in self.micro_blocks_1]
          ),
          'block_act_2': torch.stack(
              [b(h1).abs().mean().detach() + 0.05 for b in self.micro_blocks_2]
          ),
      }
      return logits, stats
    return logits

  def active_params_count(self):
    p_in = self.in_proj.weight.numel() + self.in_proj.bias.numel()
    eff_e1 = self.edge_mask_1 * self.node_mask_1.unsqueeze(1)
    eff_e2 = (
        self.edge_mask_2
        * self.node_mask_2.unsqueeze(1)
        * self.node_mask_1.unsqueeze(0)
    )
    eff_sk = self.skip_edge_mask * self.node_mask_2.unsqueeze(1)

    p_w1 = int(eff_e1.sum().item()) + int(self.node_mask_1.sum().item())
    p_w2 = int(eff_e2.sum().item()) + int(self.node_mask_2.sum().item())
    p_sk = int(eff_sk.sum().item())

    block_size = self.width * 4 * 2 + 4 + self.width
    p_b1 = int(self.block_mask_1.sum().item()) * block_size
    p_b2 = int(self.block_mask_2.sum().item()) * block_size
    p_hd = (
        int(self.node_mask_2.sum().item()) * self.head.out_features
        + self.head.bias.numel()
    )
    return p_in + p_w1 + p_w2 + p_sk + p_b1 + p_b2 + p_hd


class ModuleController(nn.Module):

  def __init__(self):
    super().__init__()
    self.net = nn.Sequential(nn.Linear(4, 12), nn.GELU(), nn.Linear(12, 1))

  def forward(self, block_acts, layer_mean, layer_std, mask):
    n_b = block_acts.size(0)
    ctx = torch.tensor([layer_mean, layer_std], device=block_acts.device).expand(
        n_b, 2
    )
    inp = torch.cat([block_acts.unsqueeze(1), ctx, mask.unsqueeze(1)], dim=1)
    return self.net(inp).squeeze(-1)


class NodeDestroyer(nn.Module):

  def __init__(self):
    super().__init__()
    self.net = nn.Sequential(nn.Linear(2, 10), nn.GELU(), nn.Linear(10, 1))

  def forward(self, in_flow, h_val):
    inp = torch.stack([in_flow, h_val], dim=1)
    return self.net(inp).squeeze(-1)


class DualStreamNodeBuilder(nn.Module):

  def __init__(self, width, n_groups=4):
    super().__init__()
    self.n_groups = n_groups
    self.group_size = width // n_groups
    self.group_branch = nn.Sequential(
        nn.Linear(self.group_size * 2, 8), nn.GELU()
    )
    self.context_branch = nn.Sequential(nn.Linear(4, 8), nn.GELU())
    self.decision_net = nn.Sequential(
        nn.Linear(16, 8), nn.GELU(), nn.Linear(8, 1)
    )

  def forward(self, h_val, edge_weights, global_loss):
    g_ctx = torch.tensor(
        [h_val.mean(), h_val.std(), edge_weights.abs().mean(), global_loss],
        device=h_val.device,
    )
    ctx_emb = self.context_branch(g_ctx)
    group_scores = []
    for g in range(self.n_groups):
      s = g * self.group_size
      e = s + self.group_size
      g_h = h_val[s:e]
      g_w = edge_weights[s:e, :].abs().mean(dim=1)
      g_emb = self.group_branch(torch.cat([g_h, g_w], dim=0))
      group_scores.append(self.decision_net(torch.cat([g_emb, ctx_emb], dim=0)))
    return torch.cat(group_scores, dim=0).repeat_interleave(self.group_size)


class EdgeController(nn.Module):

  def __init__(self):
    super().__init__()
    self.net = nn.Sequential(nn.Linear(3, 12), nn.GELU(), nn.Linear(12, 1))

  def forward(self, h_src, h_dst, w_mat):
    w_out, w_in = w_mat.shape
    src_grid = h_src.unsqueeze(0).expand(w_out, w_in)
    dst_grid = h_dst.unsqueeze(1).expand(w_out, w_in)
    inp = torch.stack([src_grid, dst_grid, w_mat], dim=-1)
    return self.net(inp).squeeze(-1)


digits = load_digits()
X_temp, X_te_raw, y_temp, y_te = train_test_split(
    digits.data,
    digits.target,
    test_size=0.25,
    stratify=digits.target,
    random_state=42,
)
X_tr_raw, X_va_raw, y_tr, y_va = train_test_split(
    X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
)

scaler = StandardScaler()
X_tr = torch.tensor(
    scaler.fit_transform(X_tr_raw), dtype=torch.float32, device=device
)
X_va = torch.tensor(
    scaler.transform(X_va_raw), dtype=torch.float32, device=device
)
X_te = torch.tensor(
    scaler.transform(X_te_raw), dtype=torch.float32, device=device
)
y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=device)
y_va_t = torch.tensor(y_va, dtype=torch.long, device=device)

in_dim, out_dim = X_tr.size(1), 10


def eval_model(model):
  model.eval()
  with torch.no_grad():
    va_logits = model(X_va)
    te_logits = model(X_te)
    va_loss = F.cross_entropy(va_logits, y_va_t).item()
    te_acc = (te_logits.argmax(dim=1).cpu().numpy() == y_te).mean() * 100.0
  return va_loss, te_acc


anchor_net = PlasticMetabolicNet(
    in_dim, out_dim, width=24, n_micro_blocks=4
).to(device)
opt_base = torch.optim.AdamW(
    anchor_net.parameters(), lr=0.006, weight_decay=1e-3
)
for _ in range(90):
  anchor_net.train()
  opt_base.zero_grad()
  F.cross_entropy(anchor_net(X_tr), y_tr_t).backward()
  opt_base.step()

anchor_loss, anchor_te_acc = eval_model(anchor_net)
init_params = anchor_net.active_params_count()

print('=' * 94)
print(
    f'СТАРТОВЫЙ ЭТАЛОН (Базовый MLP) | Активных параметров: {init_params} |'
    f' Val Loss: {anchor_loss:.4f} | Test Acc: {anchor_te_acc:.2f}%'
)
print('=' * 94)

mod_destroyer = ModuleController().to(device)
mod_builder = ModuleController().to(device)
node_destroyer = NodeDestroyer().to(device)
node_builder = DualStreamNodeBuilder(24, n_groups=4).to(device)
edge_destroyer = EdgeController().to(device)
edge_builder = EdgeController().to(device)


def run_evolution_phase(
    phase_name,
    cycles,
    destroyer,
    builder,
    apply_surgery_fn,
    anchor_model,
    cur_loss,
    cur_acc,
):
  print(f'\n--- {phase_name} ({cycles} циклов) ---')
  opt_ctrl = torch.optim.Adam(
      list(destroyer.parameters()) + list(builder.parameters()), lr=0.025
  )
  accepted = 0

  for step in range(1, cycles + 1):
    twin = copy.deepcopy(anchor_model)
    twin.eval()
    with torch.no_grad():
      _, stats = twin(X_tr, return_stats=True)

    log_prob_action = apply_surgery_fn(twin, destroyer, builder, stats, cur_loss)

    opt_twin = torch.optim.AdamW(twin.parameters(), lr=0.005, weight_decay=1e-3)
    for _ in range(32):
      twin.train()
      opt_twin.zero_grad()
      F.cross_entropy(twin(X_tr), y_tr_t).backward()
      opt_twin.step()

    new_loss, new_acc = eval_model(twin)
    advantage = cur_loss - new_loss

    opt_ctrl.zero_grad()
    ctrl_loss = -(log_prob_action.sum()) * advantage * 30.0
    ctrl_loss.backward()
    opt_ctrl.step()

    if new_loss < cur_loss:
      anchor_model = twin
      cur_loss = new_loss
      cur_acc = new_acc
      accepted += 1
      print(
          f'  [Цикл {step:2d}] УСПЕХ! Новый эталон -> Val Loss: {cur_loss:.4f} |'
          f' Test Acc: {cur_acc:.2f}% | Активных параметров:'
          f' {anchor_model.active_params_count()}'
      )

  print(
      f'Итог фазы: принято улучшений {accepted}/{cycles} | Текущий Test Acc:'
      f' {cur_acc:.2f}%'
  )
  return anchor_model, cur_loss, cur_acc

def macro_surgery(twin, m_dest, m_build, stats, cur_loss):
  m_val = stats['block_act_2']
  h_m = stats['h2_mean'].mean().item()
  h_s = stats['h2_mean'].std().item()
  probs_add = torch.sigmoid(m_build(m_val, h_m, h_s, twin.block_mask_2))
  probs_del = torch.sigmoid(m_dest(m_val, h_m, h_s, twin.block_mask_2))

  inactive = torch.where(twin.block_mask_2 < 0.5)[0]
  log_p = torch.tensor(0.0, device=device)
  if inactive.numel() > 0:
    pick = torch.multinomial(probs_add[inactive] + 1e-4, 1).squeeze()
    idx_a = inactive[pick]
    twin.block_mask_2[idx_a] = 1.0
    log_p = log_p + torch.log(probs_add[idx_a] + 1e-6)

  active = torch.where(twin.block_mask_2 > 0.5)[0]
  if active.numel() > 2:
    pick = torch.multinomial(probs_del[active] + 1e-4, 1).squeeze()
    idx_d = active[pick]
    twin.block_mask_2[idx_d] = 0.0
    log_p = log_p + torch.log(probs_del[idx_d] + 1e-6)
  return log_p


def meso_surgery(twin, n_dest, n_build, stats, cur_loss):
  p_del = torch.sigmoid(n_dest(stats['in_flow_1'], stats['h1_mean']))
  p_add = torch.sigmoid(n_build(stats['h1_mean'], twin.w1.weight.detach(), cur_loss))
  log_p = torch.tensor(0.0, device=device)

  active = torch.where(twin.node_mask_1 > 0.5)[0]
  if active.numel() > 12:
    picks = torch.multinomial(p_del[active] + 1e-4, 2, replacement=False)
    chosen_d = active[picks]
    twin.node_mask_1[chosen_d] = 0.0
    log_p = log_p + torch.log(p_del[chosen_d] + 1e-6).sum()

  inactive = torch.where(twin.node_mask_1 < 0.5)[0]
  if inactive.numel() >= 3:
    picks = torch.multinomial(p_add[inactive] + 1e-4, 3, replacement=False)
    chosen_a = inactive[picks]
    twin.node_mask_1[chosen_a] = 1.0
    log_p = log_p + torch.log(p_add[chosen_a] + 1e-6).sum()
  return log_p


def micro_surgery(twin, e_dest, e_build, stats, cur_loss):
  p_del = torch.sigmoid(e_dest(stats['h1_mean'], stats['h2_mean'], twin.w2.weight.detach())).view(-1)
  p_add = torch.sigmoid(e_build(stats['h0_mean'], stats['h2_mean'], twin.skip_1_to_3.weight.detach())).view(-1)
  log_p = torch.tensor(0.0, device=device)

  flat_e2 = twin.edge_mask_2.view(-1)
  act_e = torch.where(flat_e2 > 0.5)[0]
  if act_e.numel() > 250:
    picks = torch.multinomial(p_del[act_e] + 1e-4, 15, replacement=False)
    ch_d = act_e[picks]
    flat_e2[ch_d] = 0.0
    log_p = log_p + torch.log(p_del[ch_d] + 1e-6).mean()

  flat_sk = twin.skip_edge_mask.view(-1)
  inact_sk = torch.where(flat_sk < 0.5)[0]
  if inact_sk.numel() > 25:
    picks = torch.multinomial(p_add[inact_sk] + 1e-4, 25, replacement=False)
    ch_a = inact_sk[picks]
    flat_sk[ch_a] = 1.0
    log_p = log_p + torch.log(p_add[ch_a] + 1e-6).mean()
  return log_p


anchor_net, anchor_loss, anchor_te_acc = run_evolution_phase('ФАЗА 1 (МАКРО): Строитель и Разрушитель мини-нейросетей', 8, mod_destroyer, mod_builder, macro_surgery, anchor_net, anchor_loss, anchor_te_acc)
anchor_net, anchor_loss, anchor_te_acc = run_evolution_phase('ФАЗА 2 (МЕЗО): Двухпоточный Строитель и Разрушитель нейронов', 8, node_destroyer, node_builder, meso_surgery, anchor_net, anchor_loss, anchor_te_acc)
anchor_net, anchor_loss, anchor_te_acc = run_evolution_phase('ФАЗА 3 (МИКРО): Строитель и Разрушитель рёбер', 8, edge_destroyer, edge_builder, micro_surgery, anchor_net, anchor_loss, anchor_te_acc)

print('\n' + '=' * 94)
print(f'ФИНАЛЬНЫЙ РЕЗУЛЬТАТ ПОСЛЕ 3 ФАЗ (6 КОНТРОЛЛЕРОВ) | Время: {time.time()-t0:.1f}s')
print(f'Было: {init_params} парам. (Test Acc 94.67%) -> Стало: {anchor_net.active_params_count()} парам. (Val Loss {anchor_loss:.4f} | Test Acc {anchor_te_acc:.2f}%)')
print('=' * 94)
