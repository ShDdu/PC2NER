import math

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import AutoModel
from einops import rearrange, repeat
import torch.nn.functional as F
from timm.models.layers import  trunc_normal_
class LayerNorm(nn.Module):
    def __init__(self, input_dim, cond_dim=0, center=True, scale=True, epsilon=None, conditional=False,
                 hidden_units=None, hidden_activation='linear', hidden_initializer='xaiver', **kwargs):
        super(LayerNorm, self).__init__()
        """
        input_dim: inputs.shape[-1]
        cond_dim: cond.shape[-1]
        """
        self.center = center
        self.scale = scale
        self.conditional = conditional
        self.hidden_units = hidden_units
        self.hidden_initializer = hidden_initializer
        self.epsilon = epsilon or 1e-12
        self.input_dim = input_dim
        self.cond_dim = cond_dim

        if self.center:
            self.beta = nn.Parameter(torch.zeros(input_dim))
        if self.scale:
            self.gamma = nn.Parameter(torch.ones(input_dim))

        if self.conditional:
            if self.hidden_units is not None:
                self.hidden_dense = nn.Linear(in_features=self.cond_dim, out_features=self.hidden_units, bias=False)
            if self.center:
                self.beta_dense = nn.Linear(in_features=self.cond_dim, out_features=input_dim, bias=False)
            if self.scale:
                self.gamma_dense = nn.Linear(in_features=self.cond_dim, out_features=input_dim, bias=False)

        self.initialize_weights()

    def initialize_weights(self):

        if self.conditional:
            if self.hidden_units is not None:
                if self.hidden_initializer == 'normal':
                    torch.nn.init.normal(self.hidden_dense.weight)
                elif self.hidden_initializer == 'xavier':  # glorot_uniform
                    torch.nn.init.xavier_uniform_(self.hidden_dense.weight)

            if self.center:
                torch.nn.init.constant_(self.beta_dense.weight, 0)
            if self.scale:
                torch.nn.init.constant_(self.gamma_dense.weight, 0)

    def forward(self, inputs, cond=None):
        if self.conditional:
            if self.hidden_units is not None:
                cond = self.hidden_dense(cond)

            for _ in range(len(inputs.shape) - len(cond.shape)):
                cond = cond.unsqueeze(1)  # cond = K.expand_dims(cond, 1)

            if self.center:
                beta = self.beta_dense(cond) + self.beta
            if self.scale:
                gamma = self.gamma_dense(cond) + self.gamma
        else:
            if self.center:
                beta = self.beta
            if self.scale:
                gamma = self.gamma

        outputs = inputs
        if self.center:
            mean = torch.mean(outputs, dim=-1).unsqueeze(-1)  #期望均值
            outputs = outputs - mean   #词本身向量减去期望
        if self.scale:
            variance = torch.mean(outputs ** 2, dim=-1).unsqueeze(-1)
            std = (variance + self.epsilon) ** 0.5
            outputs = outputs / std
            outputs = outputs * gamma
        if self.center:
            outputs = outputs + beta

        return outputs


# class ConvolutionLayer(nn.Module):
#     def __init__(self, input_size, channels, dilation, dropout=0.1):
#         super(ConvolutionLayer, self).__init__()
#         self.base = nn.Sequential(
#             nn.Dropout2d(dropout),
#             nn.Conv2d(input_size, channels, kernel_size=1),
#             nn.GELU(),
#         )
#
#         self.convs = nn.ModuleList(
#             [nn.Conv2d(channels, channels, kernel_size=3, groups=channels, dilation=d, padding=d) for d in dilation])
#
#     def forward(self, x):
#         x = x.permute(0, 3, 1, 2).contiguous()
#         x = self.base(x)
#
#         outputs = []
#         for conv in self.convs:
#             x = conv(x)
#             x = F.gelu(x)
#             outputs.append(x)
#         outputs = torch.cat(outputs, dim=1)
#         outputs = outputs.permute(0, 2, 3, 1).contiguous()
#         return outputs

class ConvolutionLayer(nn.Module):
    def __init__(self, input_size, channels, dilation, dropout=0.1):
        super(ConvolutionLayer, self).__init__()
        self.base = nn.Sequential(
            nn.Dropout2d(dropout),
            nn.Conv2d(input_size, channels, kernel_size=1),
            nn.GELU(),
        )

        self.convs = nn.ModuleList(
            [nn.Conv2d(channels, channels, kernel_size=3, groups=channels, dilation=d, padding=d) for d in dilation])


    def forward(self, x):
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.base(x)

        outputs = []
        for conv in self.convs:
            x = conv(x)
            x = F.gelu(x)
            outputs.append(x)
        outputs = torch.cat(outputs, dim=1)
        outputs = outputs.permute(0, 2, 3, 1).contiguous()
        return outputs
class Biaffine(nn.Module):
    def __init__(self, n_in, n_out=1, bias_x=True, bias_y=True):
        super(Biaffine, self).__init__()

        self.n_in = n_in
        self.n_out = n_out
        self.bias_x = bias_x
        self.bias_y = bias_y
        weight = torch.zeros((n_out, n_in + int(bias_x), n_in + int(bias_y)))
        nn.init.xavier_normal_(weight)
        self.weight = nn.Parameter(weight, requires_grad=True)

    def extra_repr(self):
        s = f"n_in={self.n_in}, n_out={self.n_out}"
        if self.bias_x:
            s += f", bias_x={self.bias_x}"
        if self.bias_y:
            s += f", bias_y={self.bias_y}"

        return s

    def forward(self, x, y):
        if self.bias_x:
            x = torch.cat((x, torch.ones_like(x[..., :1])), -1)
        if self.bias_y:
            y = torch.cat((y, torch.ones_like(y[..., :1])), -1)
        # [batch_size, n_out, seq_len, seq_len]
        s = torch.einsum('bxi,oij,byj->boxy', x, self.weight, y)
        # remove dim 1 if n_out == 1
        s = s.permute(0, 2, 3, 1)

        return s


class MLP(nn.Module):
    def __init__(self, n_in, n_out, dropout=0):
        super().__init__()

        self.linear = nn.Linear(n_in, n_out)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.dropout(x)
        x = self.linear(x)
        x = self.activation(x)
        return x





class Model(nn.Module):
    def __init__(self, config):
        super(Model, self).__init__()
        self.use_bert_last_4_layers = config.use_bert_last_4_layers

        self.lstm_hid_size = config.lstm_hid_size
        self.conv_hid_size = config.conv_hid_size

        self.lstm_input_size = 0


        path = config.bert_name
        self.bert = AutoModel.from_pretrained(path, output_hidden_states=True)

        self.lstm_input_size += config.bert_hid_size

        self.dis_embs = nn.Embedding(20, config.dist_emb_size)
        self.reg_embs = nn.Embedding(3, config.type_emb_size)

        self.encoder = nn.LSTM(self.lstm_input_size, config.lstm_hid_size // 2, num_layers=1, batch_first=True,
                               bidirectional=True)


        self.dropout = nn.Dropout(config.emb_dropout)

        self.cln = LayerNorm(config.lstm_hid_size, config.lstm_hid_size, conditional=True)

        self.proto = torch.stack([torch.zeros(config.num_prototype, config.proto_size)  for _ in range(config.label_num) ])
        self.prototypes = nn.Parameter(self.proto, requires_grad=True)
        trunc_normal_(self.prototypes, std=0.02)
        # torch.nn.init.xavier_normal_(self.prototypes.data)
        self.proj_head = ProjectionHead(config.proto_size, config.proto_size)  # add
        self.feat_norm = nn.LayerNorm(config.proto_size)  # add
        self.mask_norm = nn.LayerNorm(config.label_num)  # add
        self.num_classes = config.label_num
        self.gamma = 0.999  # add
        self.num_prototype = config.num_prototype  # add
        self.update_prototype = True  # add
        self.proto_norm = nn.LayerNorm(config.proto_size) # add
        conv_input_size = config.lstm_hid_size + config.dist_emb_size + config.type_emb_size
        self.convLayer = ConvolutionLayer(conv_input_size, config.conv_hid_size, config.dilation, config.conv_dropout)
        # self.cnn = MaskCNN(conv_input_size, config.conv_hid_size, 512, kernel_size=1, depth=4)
        # self.spnet = SPHead(config.proto_size, config.proto_size, nn.BatchNorm2d)
        self.atten = StripPooling(config.conv_hid_size*len(config.dilation))


    def forward(self, bert_inputs, grid_mask2d, dist_inputs, pieces2word, sent_length, grid_labels=None):
        '''
        :param bert_inputs: [B, L']
        :param grid_mask2d: [B, L, L]
        :param dist_inputs: [B, L, L]
        :param pieces2word: [B, L, L']
        :param sent_length: [B]
        :return:
        '''
        bert_embs = self.bert(input_ids=bert_inputs, attention_mask=bert_inputs.ne(0).float())
        if self.use_bert_last_4_layers:
            bert_embs = torch.stack(bert_embs[2][-4:], dim=-1).mean(-1)
        else:
            bert_embs = bert_embs[0]

        length = pieces2word.size(1)

        min_value = torch.min(bert_embs).item()

        # Max pooling word representations from pieces
        _bert_embs = bert_embs.unsqueeze(1).expand(-1, length, -1, -1)
        _bert_embs = torch.masked_fill(_bert_embs, pieces2word.eq(0).unsqueeze(-1), min_value)
        word_reps, _ = torch.max(_bert_embs, dim=2)

        word_reps = self.dropout(word_reps)
        packed_embs = pack_padded_sequence(word_reps, sent_length.cpu(), batch_first=True, enforce_sorted=False)
        packed_outs, (hidden, _) = self.encoder(packed_embs)
        word_reps, _ = pad_packed_sequence(packed_outs, batch_first=True, total_length=sent_length.max())

        cln = self.cln(word_reps.unsqueeze(2), word_reps.unsqueeze(1))



        dis_emb = self.dis_embs(dist_inputs)
        tril_mask = torch.tril(grid_mask2d.clone().long())
        reg_inputs = tril_mask + grid_mask2d.clone().long()
        reg_emb = self.reg_embs(reg_inputs)

        conv_inputs = torch.cat([dis_emb, reg_emb, cln], dim=-1)

        conv_inputs = torch.masked_fill(conv_inputs, grid_mask2d.eq(0).unsqueeze(-1), 0.0)
        conv_outputs = self.convLayer(conv_inputs)
        conv_outputs = torch.masked_fill(conv_outputs, grid_mask2d.eq(0).unsqueeze(-1), 0.0)

        atten_outputs = self.atten(conv_outputs)
        atten_outputs = torch.masked_fill(atten_outputs, grid_mask2d.eq(0).unsqueeze(-1), 0.0)


        proto_inputs = torch.cat([cln, atten_outputs], dim=-1)
        #spnet = self.spnet(proto_inputs.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

        o = self.proj_head(proto_inputs)  # add

        _c = rearrange(o, 'b  h w c-> (b h w) c')
        _c = self.feat_norm(_c) # add
        _c = l2_normalize(_c)   # add

        self.prototypes.data.copy_(l2_normalize(self.prototypes)) # add

        # n: h*w, k: num_class, m: num_prototype
        # masks = torch.einsum('nd,kmd->nmk', _c, self.prototypes)  # add
        masks = torch.einsum('nd,kmd->nmk', torch.dropout(_c, 0.5, self.training), self.prototypes) # add

        b, h, w, c = cln.size()
        out_seg = torch.amax(masks, dim=1)   # add
        out_seg = self.mask_norm(out_seg)   # add
        out_seg = rearrange(out_seg, "(b h w) k -> b k h w", b=b, h=h)    # add


        if grid_labels is not None: # add
            gt_seg = grid_labels.view(-1)
            # gt_seg = grid_labels
            contrast_logits, contrast_target = self.prototype_learning(_c, out_seg, gt_seg, masks)
            return {'seg': out_seg, 'logits': contrast_logits, 'target': contrast_target, 'c': o}

        return {'seg':out_seg}


    def prototype_learning(self, _c, out_seg, gt_seg, masks):
        pred_seg = torch.max(out_seg, 1)[1]
        mask = (gt_seg == pred_seg.view(-1))

        cosine_similarity = torch.mm(_c, self.prototypes.view(-1, self.prototypes.shape[-1]).t())

        proto_logits = cosine_similarity
        proto_target = gt_seg.clone().float()

        # clustering for each class
        protos = self.prototypes.data.clone()
        for k in range(self.num_classes):
            init_q = masks[..., k]
            init_q = init_q[gt_seg == k, ...]
            if init_q.shape[0] == 0:
                continue

            q, indexs = distributed_sinkhorn(init_q)

            m_k = mask[gt_seg == k]

            c_k = _c[gt_seg == k, ...]

            m_k_tile = repeat(m_k, 'n -> n tile', tile=self.num_prototype)

            m_q = q * m_k_tile  # n x self.num_prototype

            c_k_tile = repeat(m_k, 'n -> n tile', tile=c_k.shape[-1])

            c_q = c_k * c_k_tile  # n x embedding_dim

            f = m_q.transpose(0, 1) @ c_q  # self.num_prototype x embedding_dim

            n = torch.sum(m_q, dim=0)

            if torch.sum(n) > 0 and self.update_prototype is True:
                f = F.normalize(f, p=2, dim=-1)

                new_value = momentum_update(old_value=protos[k, n != 0, :], new_value=f[n != 0, :],
                                            momentum=self.gamma, debug=False)
                protos[k, n != 0, :] = new_value

            proto_target[gt_seg == k] = indexs.float() + (self.num_prototype * k)

        self.prototypes = nn.Parameter(l2_normalize(protos), requires_grad=False)


        return proto_logits, proto_target




class StripPooling(nn.Module):
    """
    Reference:
    """
    def __init__(self, in_channels):
        super(StripPooling, self).__init__()

        self.linear_head = nn.Sequential(nn.Linear(in_channels, in_channels),
                                nn.LayerNorm(in_channels),
                                nn.GELU())
        self.linear_tail = nn.Sequential(nn.Linear(in_channels, in_channels),
                                nn.LayerNorm(in_channels),
                                nn.GELU())

        # self.pool_avg_head = nn.AdaptiveAvgPool2d((1, None))
        # self.pool_avg_tail = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_avg_head = nn.AdaptiveAvgPool2d((1, None))
        self.pool_avg_tail = nn.AdaptiveAvgPool2d((None, 1))

        self.avg_linear_rel_head = nn.Sequential(nn.Linear(in_channels, in_channels),
                                                 nn.GELU())

        self.avg_linear_rel_tail = nn.Sequential(nn.Linear(in_channels, in_channels),
                                                 nn.GELU())

        self.sig = nn.Sigmoid()




    def forward(self, x, iter=3):
        b, h, w, c = x.size()
        base = x
        x_head = self.linear_head(x).permute(0, 3, 1, 2)
        x_tail = self.linear_tail(x).permute(0, 3, 1, 2)


        avg_atten_head = self.avg_linear_rel_head(self.pool_avg_head(x_head).expand(-1,-1,h,-1).permute(0,2,3,1))
        avg_atten_tail= self.avg_linear_rel_tail(self.pool_avg_tail(x_tail).expand(-1,-1,-1, h).permute(0,2,3,1))

        # Ace04和Genia数据集sigmoid效果好一点
        # avg_atten_h = self.sig(avg_atten_head)
        # avg_atten_t = self.sig(avg_atten_tail)

        # Ace05数据集不sigmoid，直接乘效果好一点
        avg_atten_h = avg_atten_head
        avg_atten_t = avg_atten_tail

        h_out = avg_atten_h * base
        t_out = avg_atten_t * base


        out = torch.cat([h_out, t_out], dim=-1)

        return out





def momentum_update(old_value, new_value, momentum, debug=False):
    update = momentum * old_value + (1 - momentum) * new_value
    if debug:
        print("old prot: {:.3f} x |{:.3f}|, new val: {:.3f} x |{:.3f}|, result= |{:.3f}|".format(
            momentum, torch.norm(old_value, p=2), (1 - momentum), torch.norm(new_value, p=2),
            torch.norm(update, p=2)))
    return update


def l2_normalize(x):
    return F.normalize(x, p=2, dim=-1)

def distributed_sinkhorn(out, sinkhorn_iterations=3, epsilon=0.05):
    L = torch.exp(out / epsilon).t() # K x B
    B = L.shape[1]
    K = L.shape[0]

    # make the matrix sums to 1
    sum_L = torch.sum(L)
    L /= sum_L

    for _ in range(sinkhorn_iterations):
        L /= torch.sum(L, dim=1, keepdim=True)
        L /= K

        L /= torch.sum(L, dim=0, keepdim=True)
        L /= B

    L *= B
    L = L.t()

    indexs = torch.argmax(L, dim=1)
    # L = torch.nn.functional.one_hot(indexs, num_classes=L.shape[1]).float()
    L = F.gumbel_softmax(L, tau=0.5, hard=True)

    return L, indexs


class ProjectionHead(nn.Module):
    def __init__(self, dim_in, proj_dim=256):
        super(ProjectionHead, self).__init__()
        self.proj = nn.Sequential(
            nn.Linear(dim_in, dim_in),
            nn.GELU(),
            nn.Linear(dim_in, proj_dim)
        )

    def forward(self, x):
        return self.proj(x)


