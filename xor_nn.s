// XOR Neural Network in pure ARM64 Assembly for Apple Silicon 
// Adjusted for Apple's Stack-based Variadic Calling Convention (Mach-O)

.section __DATA,__data
.balign 16

// --- Training Data ---
train_data:
    .single 0.0, 0.0, 0.0
    .single 0.0, 1.0, 1.0
    .single 1.0, 0.0, 1.0
    .single 1.0, 1.0, 0.0

// --- Parameters ---
num_epochs:    .word 10000
learning_rate: .single 0.5

// --- Weights and Biases (Initialized) ---
w1: .single 0.5
w2: .single 0.3
w3: .single 0.7
w4: .single 0.2
w5: .single 0.4
w6: .single 0.6
b1: .single 0.1
b2: .single 0.1
b3: .single 0.1

// --- Intermediate Buffers ---
save_x1: .single 0.0
save_x2: .single 0.0
save_target: .single 0.0
h1:      .single 0.0
h2:      .single 0.0
output:  .single 0.0
error:   .single 0.0
d_out:   .single 0.0
d_h1:    .single 0.0
d_h2:    .single 0.0

// --- Strings ---
fmt_header: .asciz "Training complete (10000 epochs)\n"
fmt_result: .asciz "Input: %.1f, %.1f | Target: %.1f | Output: %.4f\n"

.section __TEXT,__text
.globl _main
.balign 4

// Macro for loading from page-offset
.macro LDR_LBL reg, label
    adrp x16, \label@PAGE
    ldr \reg, [x16, \label@PAGEOFF]
.endm

.macro STR_LBL reg, label
    adrp x16, \label@PAGE
    str \reg, [x16, \label@PAGEOFF]
.endm

// ==========================================
// SIGMOID: s0 = 1 / (1 + exp(-s0))
// ==========================================
_sigmoid:
    stp x29, x30, [sp, -16]!
    mov x29, sp
    fneg s0, s0
    bl _expf
    fmov s1, #1.0
    fadd s0, s0, s1
    fdiv s0, s1, s0
    ldp x29, x30, [sp], 16
    ret

// ==========================================
// FORWARD PASS
// ==========================================
_forward_pass:
    stp x29, x30, [sp, -16]!
    mov x29, sp

    // h1 = sig(w1*x1 + w2*x2 + b1)
    LDR_LBL s0, save_x1
    LDR_LBL s1, save_x2
    LDR_LBL s2, w1
    fmul s2, s2, s0
    LDR_LBL s3, w2
    fmul s3, s3, s1
    fadd s2, s2, s3
    LDR_LBL s3, b1
    fadd s0, s2, s3
    bl _sigmoid
    STR_LBL s0, h1

    // h2 = sig(w3*x1 + w4*x2 + b2)
    LDR_LBL s0, save_x1
    LDR_LBL s1, save_x2
    LDR_LBL s2, w3
    fmul s2, s2, s0
    LDR_LBL s3, w4
    fmul s3, s3, s1
    fadd s2, s2, s3
    LDR_LBL s3, b2
    fadd s0, s2, s3
    bl _sigmoid
    STR_LBL s0, h2

    // out = sig(w5*h1 + w6*h2 + b3)
    LDR_LBL s0, h1
    LDR_LBL s1, h2
    LDR_LBL s2, w5
    fmul s2, s2, s0
    LDR_LBL s3, w6
    fmul s3, s3, s1
    fadd s2, s2, s3
    LDR_LBL s3, b3
    fadd s0, s2, s3
    bl _sigmoid
    STR_LBL s0, output

    ldp x29, x30, [sp], 16
    ret

// ==========================================
// BACKPROP
// ==========================================
_backprop:
    // d_out = (target - out) * out * (1 - out)
    LDR_LBL s0, save_target
    LDR_LBL s1, output
    fsub s0, s0, s1           // s0 = error
    fmov s2, #1.0
    fsub s2, s2, s1           // (1 - out)
    fmul s1, s1, s2           // out * (1 - out)
    fmul s0, s0, s1           // delta_out
    STR_LBL s0, d_out

    // d_h1 = d_out * w5 * h1 * (1 - h1)
    LDR_LBL s1, w5
    fmul s0, s0, s1           // d_out * w5
    LDR_LBL s1, h1
    fmov s2, #1.0
    fsub s2, s2, s1           // (1 - h1)
    fmul s1, s1, s2           // h1 * (1 - h1)
    fmul s0, s0, s1           // delta_h1
    STR_LBL s0, d_h1

    // d_h2 = d_out * w6 * h2 * (1 - h2)
    LDR_LBL s0, d_out
    LDR_LBL s1, w6
    fmul s0, s0, s1           // d_out * w6
    LDR_LBL s1, h2
    fmov s2, #1.0
    fsub s2, s2, s1           // (1 - h2)
    fmul s1, s1, s2           // h2 * (1 - h2)
    fmul s0, s0, s1           // delta_h2
    STR_LBL s0, d_h2
    ret

// ==========================================
// UPDATES
// ==========================================
_update:
    LDR_LBL s0, learning_rate
    
    // w5 += lr * d_out * h1
    LDR_LBL s1, d_out
    LDR_LBL s2, h1
    fmul s1, s1, s0
    fmul s2, s1, s2
    LDR_LBL s3, w5
    fadd s3, s3, s2
    STR_LBL s3, w5

    // w6 += lr * d_out * h2
    LDR_LBL s1, d_out
    LDR_LBL s2, h2
    fmul s1, s1, s0
    fmul s2, s1, s2
    LDR_LBL s3, w6
    fadd s3, s3, s2
    STR_LBL s3, w6

    // b3 += lr * d_out
    LDR_LBL s1, d_out
    fmul s1, s1, s0
    LDR_LBL s3, b3
    fadd s3, s3, s1
    STR_LBL s3, b3

    // w1 += lr * d_h1 * x1
    LDR_LBL s1, d_h1
    LDR_LBL s2, save_x1
    fmul s1, s1, s0
    fmul s2, s1, s2
    LDR_LBL s3, w1
    fadd s3, s3, s2
    STR_LBL s3, w1

    // w2 += lr * d_h1 * x2
    LDR_LBL s1, d_h1
    LDR_LBL s2, save_x2
    fmul s1, s1, s0
    fmul s2, s1, s2
    LDR_LBL s3, w2
    fadd s3, s3, s2
    STR_LBL s3, w2

    // b1 += lr * d_h1
    LDR_LBL s1, d_h1
    fmul s1, s1, s0
    LDR_LBL s3, b1
    fadd s3, s3, s1
    STR_LBL s3, b1

    // w3 += lr * d_h2 * x1
    LDR_LBL s1, d_h2
    LDR_LBL s2, save_x1
    fmul s1, s1, s0
    fmul s2, s1, s2
    LDR_LBL s3, w3
    fadd s3, s3, s2
    STR_LBL s3, w3

    // w4 += lr * d_h2 * x2
    LDR_LBL s1, d_h2
    LDR_LBL s2, save_x2
    fmul s1, s1, s0
    fmul s2, s1, s2
    LDR_LBL s3, w4
    fadd s3, s3, s2
    STR_LBL s3, w4

    // b2 += lr * d_h2
    LDR_LBL s1, d_h2
    fmul s1, s1, s0
    LDR_LBL s3, b2
    fadd s3, s3, s1
    STR_LBL s3, b2
    ret

// ==========================================
// MAIN
// ==========================================
_main:
    // Standard Mach-O Prologue - Save all callee-saved registers
    stp x29, x30, [sp, -208]!   // Allocate 208 bytes (16-byte aligned)
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]

    // Training Loop
    mov w19, #0               // w19 = epoch counter
    LDR_LBL w20, num_epochs

.epoch:
    cmp w19, w20
    b.ge .done_training

    mov w21, #0               // w21 = sample counter
    adrp x22, train_data@PAGE
    add x22, x22, train_data@PAGEOFF

.sample:
    cmp w21, #4
    b.ge .next_epoch

    ldr s0, [x22]             // x1
    ldr s1, [x22, #4]         // x2
    ldr s2, [x22, #8]         // target
    STR_LBL s0, save_x1
    STR_LBL s1, save_x2
    STR_LBL s2, save_target

    bl _forward_pass
    bl _backprop
    bl _update

    add x22, x22, #12
    add w21, w21, #1
    b .sample

.next_epoch:
    add w19, w19, #1
    b .epoch

.done_training:
    // Print Header
    adrp x0, fmt_header@PAGE
    add x0, x0, fmt_header@PAGEOFF
    bl _printf

    // Print Results
    mov w21, #0
    adrp x22, train_data@PAGE
    add x22, x22, train_data@PAGEOFF

.print_loop:
    cmp w21, #4
    b.ge .exit

    ldr s0, [x22]             // x1
    ldr s1, [x22, #4]         // x2
    ldr s2, [x22, #8]         // target
    STR_LBL s0, save_x1
    STR_LBL s1, save_x2
    STR_LBL s2, save_target

    bl _forward_pass          // Update output based on trained weights

    // Prepare printf args (Apple ARM64 Variadic stack convention)
    ldr s0, [x22]             // x1
    ldr s1, [x22, #4]         // x2
    ldr s2, [x22, #8]         // target
    LDR_LBL s3, output        // output
    
    fcvt d0, s0
    fcvt d1, s1
    fcvt d2, s2
    fcvt d3, s3

    // Store arguments in the outgoing argument space (at the bottom of our frame)
    str d0, [sp]              // Apple variadic args MUST start at sp
    str d1, [sp, #8]
    str d2, [sp, #16]
    str d3, [sp, #24]

    adrp x0, fmt_result@PAGE
    add x0, x0, fmt_result@PAGEOFF
    bl _printf

    add x22, x22, #12
    add w21, w21, #1
    b .print_loop

.exit:
    mov w0, #0
    bl _exit
    // Program ends here, no ret needed
