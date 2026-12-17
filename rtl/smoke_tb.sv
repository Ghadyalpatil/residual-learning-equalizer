// Phase 0 smoke test: toolchain check only (PAM4 slicer, 8-bit signed input in units of 1/16).
module pam4_slicer(input signed [7:0] y, output reg [1:0] idx);
  always @* begin
    if (y < -8'sd32)      idx = 2'd0;   // y < -2
    else if (y < 8'sd0)   idx = 2'd1;   // -2 <= y < 0
    else if (y < 8'sd32)  idx = 2'd2;   // 0 <= y < 2
    else                  idx = 2'd3;
  end
endmodule

module smoke_tb;
  reg signed [7:0] y; wire [1:0] idx; integer errs = 0;
  pam4_slicer dut(.y(y), .idx(idx));
  task chk(input signed [7:0] v, input [1:0] exp);
    begin y = v; #1; if (idx !== exp) begin errs = errs + 1; $display("FAIL y=%0d idx=%0d exp=%0d", v, idx, exp); end end
  endtask
  initial begin
    chk(-8'sd48, 0); chk(-8'sd16, 1); chk(8'sd16, 2); chk(8'sd48, 3);
    chk(-8'sd33, 0); chk(-8'sd32, 1); chk(8'sd0, 2); chk(8'sd32, 3);
    if (errs == 0) $display("RTL_SMOKE_PASS"); else $display("RTL_SMOKE_FAIL");
    $finish;
  end
endmodule
