import os


class DefaultLogger:
    def __init__(self, exp_name, log_dir):
        self.exp_name = exp_name
        self.file = open(os.path.join(log_dir, exp_name), "w")

    def _write_line(self, text):
        self.file.write(str(text) + "\n")
        self.file.flush()

    def open_log_file(self, exp_name, log_dir):
        self.file = open(os.path.join(log_dir, exp_name), "w")

    def close_log_file(self):
        self.file.close()

    def write_round(self, round):
        self._write_line("round :" + str(round))

    def write_separator(self):
        self._write_line("---------------------------")

    def write_message(self, message):
        self._write_line(message)

    def write_global_expert_bank_size(self, size):
        self._write_line("global expert bank size :" + " " + str(size))

    def write_client_mean_test_loss(self, loss):
        self._write_line("client_mean_test_loss :" + " " + format(loss, ".4f"))

    def write_client_mean_test_acc(self, acc):
        self._write_line("client_mean_test_acc :" + " " + format(acc, ".4f"))

    def write_client_worst_test_acc(self, acc):
        self._write_line("client_worst_test_acc :" + " " + format(acc, ".4f"))

    def write_test_acc(self, acc):
        self._write_line("global_test_acc :" + format(acc, ".4f"))

    def write_test_loss(self, loss):
        self._write_line("test_loss :" + format(loss, ".4f"))

    def write_mean_val_acc(self, mean_val_acc):
        self._write_line("client_mean_val_acc :" + format(mean_val_acc, ".4f"))

    def write_std_val_loss(self, std_val_loss):
        self._write_line("client_std_val_loss :" + format(std_val_loss, ".4f"))

    def write_mean_val_loss(self, mean_val_loss):
        self._write_line("client_mean_val_loss :" + format(mean_val_loss, ".4f"))

    def write_std_val_acc(self, std_val_acc):
        self._write_line("client_std_val_acc :" + format(std_val_acc, ".4f"))
