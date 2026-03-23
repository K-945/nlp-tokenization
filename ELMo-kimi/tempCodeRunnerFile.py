# 获取各层输出
        embedded = self.embedding(x)  # [batch, seq, embed_dim]
        
        layer_outputs = [embedded]
        current_input = embedded
        
        for lstm in self.lstm_layers:
            lstm_out, _ = lstm(current_input)
            layer_outputs.append(lstm_out)
            current_input = lstm_out
        
        # 将所有层投影到相同维度 (hidden_dim * 2)
        projected_layers = []
        for i, output in enumerate(layer_outputs):
            if i == 0:
                # 第0层是embedding，需要投影
                output = self.embed_projection(output)
            # LSTM层输出已经是 hidden_dim * 2，不需要投影
            projected_layers.append(output)
        
        # 加权组合: gamma * sum(softmax(weight_i) * layer_i)
        weights = torch.softmax(self.elmo_weights, dim=0)  # [num_layers + 1]
        
        # stack: [num_layers+1, batch, seq, hidden*2]
        stacked = torch.stack(projected_layers, dim=0)
        
        # 加权求和
        # weights: [num_layers+1, 1, 1, 1]
        weights = weights.view(-1, 1, 1, 1)
        weighted_sum = (weights * stacked).sum(dim=0)  # [batch, seq, hidden*2]
        
        # 应用gamma缩放
        elmo_embed = self.elmo_gamma * weighted_sum
        
        return elmo_embed