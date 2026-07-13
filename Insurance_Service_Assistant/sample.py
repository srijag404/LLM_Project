import torch
from transformers import ( AutoTokenizer,AutoModelForCausalLM,
    Trainer,TrainingArguments,DataCollatorForLanguageModeling
)


model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


model = AutoModelForCausalLM.from_pretrained(
    model_name
)
import pandas as pd

qa_data = [
    {"Question": "What types of insurance do you offer?", "Answer": "We offer health, life, motor, travel, home, and business insurance."},
    {"Question": "How can I buy an insurance policy?", "Answer": "You can purchase a policy online or through an insurance advisor."},
    {"Question": "What documents are required to buy insurance?", "Answer": "Identity proof, address proof, and other policy-specific documents are required."},
    {"Question": "How do I renew my policy?", "Answer": "You can renew your policy online using your policy number."},
    {"Question": "Can I renew after expiry?", "Answer": "Yes, within the grace period depending on the policy."},
    {"Question": "How do I check my policy status?", "Answer": "Log in to your account and enter your policy details."},
    {"Question": "What is an insurance premium?", "Answer": "A premium is the amount you pay to keep your policy active."},
    {"Question": "Can I pay premiums monthly?", "Answer": "Yes, depending on your policy terms."},
    {"Question": "What payment methods are accepted?", "Answer": "Credit card, debit card, UPI, net banking, and wallets."},
    {"Question": "How do I download my policy document?", "Answer": "Log in to your customer portal and download the PDF."},
    {"Question": "How can I file a claim?", "Answer": "Submit a claim online or contact customer support."},
    {"Question": "What documents are needed for a claim?", "Answer": "Policy copy, identity proof, and supporting documents."},
    {"Question": "How long does claim processing take?", "Answer": "Usually between 7 and 30 working days."},
    {"Question": "Can I track my claim status?", "Answer": "Yes, using your claim reference number."},
    {"Question": "What is cashless hospitalization?", "Answer": "Treatment at network hospitals without upfront payment."},
    {"Question": "How do I find network hospitals?", "Answer": "Use the hospital locator on our website."},
    {"Question": "Does health insurance cover COVID-19?", "Answer": "Yes, if included in the policy coverage."},
    {"Question": "What is a deductible?", "Answer": "The amount you pay before insurance starts covering expenses."},
    {"Question": "What is a waiting period?", "Answer": "The time before certain benefits become available."},
    {"Question": "Can I cancel my policy?", "Answer": "Yes, according to the cancellation terms."},
    {"Question": "Will I get a refund after cancellation?", "Answer": "Refund depends on policy conditions."},
    {"Question": "Can I change my nominee?", "Answer": "Yes, by submitting a nominee update request."},
    {"Question": "How do I update my address?", "Answer": "Submit an address update request with proof."},
    {"Question": "Can I update my phone number?", "Answer": "Yes, through your online account."},
    {"Question": "What is life insurance?", "Answer": "It provides financial support to your family after your death."},
    {"Question": "What is term insurance?", "Answer": "A life insurance policy providing coverage for a fixed period."},
    {"Question": "What is whole life insurance?", "Answer": "Coverage that lasts for your entire lifetime."},
    {"Question": "What is motor insurance?", "Answer": "Insurance that covers your vehicle against damages and liabilities."},
    {"Question": "Is third-party insurance mandatory?", "Answer": "Yes, for all vehicles as per law."},
    {"Question": "What is comprehensive motor insurance?", "Answer": "It covers third-party and own vehicle damages."},
    {"Question": "Does insurance cover theft?", "Answer": "Yes, if theft coverage is included."},
    {"Question": "What is zero depreciation cover?", "Answer": "It reduces depreciation deductions during claims."},
    {"Question": "Can I transfer my insurance?", "Answer": "Yes, subject to policy terms."},
    {"Question": "How do I transfer vehicle insurance?", "Answer": "Submit ownership transfer documents."},
    {"Question": "What is travel insurance?", "Answer": "It covers travel-related risks like medical emergencies and trip cancellations."},
    {"Question": "Does travel insurance cover lost baggage?", "Answer": "Yes, if included in the policy."},
    {"Question": "Does travel insurance cover flight cancellation?", "Answer": "Yes, depending on the policy."},
    {"Question": "What is home insurance?", "Answer": "It protects your home against damages and losses."},
    {"Question": "Does home insurance cover natural disasters?", "Answer": "Yes, if specified in the policy."},
    {"Question": "Can I insure my business?", "Answer": "Yes, business insurance plans are available."},
    {"Question": "How do I contact customer support?", "Answer": "You can call, email, or use live chat."},
    {"Question": "What are customer support timings?", "Answer": "24/7 support is available for emergencies."},
    {"Question": "Can I purchase insurance online?", "Answer": "Yes, through our website or mobile app."},
    {"Question": "How do I reset my account password?", "Answer": "Use the 'Forgot Password' option."},
    {"Question": "Is online payment secure?", "Answer": "Yes, payments are encrypted and secure."},
    {"Question": "What is policy maturity?", "Answer": "The date when your policy term ends."},
    {"Question": "What is a grace period?", "Answer": "Extra time allowed to pay premiums after the due date."},
    {"Question": "What happens if I miss a premium?", "Answer": "Your policy may lapse after the grace period."},
    {"Question": "Can a lapsed policy be revived?", "Answer": "Yes, within the revival period."},
    {"Question": "What is policy surrender?", "Answer": "Closing a policy before maturity."},
    {"Question": "Can I increase my coverage?", "Answer": "Yes, depending on eligibility."},
    {"Question": "Can I reduce my premium?", "Answer": "Choosing lower coverage may reduce premiums."},
    {"Question": "What is a rider?", "Answer": "An optional benefit added to your insurance policy."},
    {"Question": "What is accidental death benefit?", "Answer": "Additional payout for accidental death."},
    {"Question": "What is critical illness cover?", "Answer": "Coverage for specified serious illnesses."},
    {"Question": "Can senior citizens buy health insurance?", "Answer": "Yes, senior citizen plans are available."},
    {"Question": "Is maternity covered?", "Answer": "Yes, after the waiting period if included."},
    {"Question": "What is pre-existing disease coverage?", "Answer": "Coverage starts after the waiting period."},
    {"Question": "What is no-claim bonus?", "Answer": "A reward for not making claims during the policy term."},
    {"Question": "Can I claim multiple times?", "Answer": "Yes, within policy limits."},
    {"Question": "What is policy exclusion?", "Answer": "Situations or conditions not covered."},
    {"Question": "How can I compare policies?", "Answer": "Use our online comparison tool."},
    {"Question": "Can I buy family health insurance?", "Answer": "Yes, family floater plans are available."},
    {"Question": "What is a family floater plan?", "Answer": "One health insurance policy covering the entire family."},
    {"Question": "Can children be covered?", "Answer": "Yes, dependent children can be included."},
    {"Question": "What is policy tenure?", "Answer": "The duration of insurance coverage."},
    {"Question": "How do I calculate premium?", "Answer": "Use our online premium calculator."},
    {"Question": "What factors affect premium?", "Answer": "Age, coverage amount, policy type, and risk factors."},
    {"Question": "Can smokers buy life insurance?", "Answer": "Yes, but premiums may be higher."},
    {"Question": "Can I change policy coverage later?", "Answer": "Yes, during renewal or as permitted."},
    {"Question": "Is medical checkup required?", "Answer": "It depends on age and policy type."},
    {"Question": "Can NRIs buy insurance?", "Answer": "Yes, subject to eligibility criteria."},
    {"Question": "How do I update my email?", "Answer": "Log in and update your profile."},
    {"Question": "Can I nominate multiple beneficiaries?", "Answer": "Some policies allow multiple nominees."},
    {"Question": "What is claim settlement ratio?", "Answer": "The percentage of claims settled by the insurer."},
    {"Question": "Why was my claim rejected?", "Answer": "Claims may be rejected due to exclusions or incomplete documents."},
    {"Question": "Can I appeal a rejected claim?", "Answer": "Yes, by submitting additional supporting documents."},
    {"Question": "How do I report fraud?", "Answer": "Contact our fraud reporting team immediately."},
    {"Question": "How do I update bank details?", "Answer": "Submit a bank update request with proof."},
    {"Question": "Can premiums be auto-debited?", "Answer": "Yes, enable auto-pay."},
    {"Question": "What is policy endorsement?", "Answer": "An official change made to your policy."},
    {"Question": "How do I add a rider?", "Answer": "Contact customer support during renewal."},
    {"Question": "Can I insure a used vehicle?", "Answer": "Yes, after inspection if required."},
    {"Question": "Does motor insurance cover floods?", "Answer": "Yes, under comprehensive coverage."},
    {"Question": "How do I get roadside assistance?", "Answer": "Call the emergency assistance number."},
    {"Question": "What is personal accident cover?", "Answer": "Coverage for injuries due to accidents."},
    {"Question": "Can I insure my smartphone?", "Answer": "Yes, gadget insurance is available."},
    {"Question": "Does insurance cover fire damage?", "Answer": "Yes, if included in the policy."},
    {"Question": "What is sum insured?", "Answer": "The maximum amount payable under the policy."},
    {"Question": "Can I get tax benefits?", "Answer": "Yes, eligible policies qualify under tax laws."},
    {"Question": "How do I contact an agent?", "Answer": "Use the agent locator or customer support."},
    {"Question": "What if I lose my policy document?", "Answer": "Download a duplicate copy online."},
    {"Question": "Can I have multiple insurance policies?", "Answer": "Yes, you can hold multiple policies."},
    {"Question": "What is insurance portability?", "Answer": "Transfer your policy to another insurer while keeping benefits."},
    {"Question": "How do I check renewal due date?", "Answer": "Log in to your account or check your email."},
    {"Question": "How do I register an account?", "Answer": "Click Sign Up and complete the registration."},
    {"Question": "What is claim intimation?", "Answer": "The first notification to the insurer about a claim."},
    {"Question": "Can I chat with customer support?", "Answer": "Yes, live chat is available."},
    {"Question": "Do you provide 24/7 assistance?", "Answer": "Yes, emergency support is available 24/7."},
    {"Question": "How do I close my account?", "Answer": "Contact customer support for account closure."},
    {"Question": "Where can I get more information?", "Answer": "Visit our website or contact customer support."}
]

df = pd.DataFrame(qa_data)

print(df)
print("\nTotal Questions:", len(df))

# Optional: Save to CSV
df.to_csv("insurance_services_100_qa.csv", index=False)

# Optional: Save to Excel
df.to_excel("insurance_services_100_qa.xlsx", index=False)
from datasets import load_dataset
df.to_json("train_data.json",orient="records",indent=4)
dataset=load_dataset("json",data_files="train_data.json")
print(dataset)
def formatting(data):
  return {
      "text":f"""### Question:{data["Question"]}
                 ### Answer:{data["Answer"]}"""
        }
dataset=dataset["train"].map(formatting)
print(dataset)
from transformers import AutoTokenizer

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

tokenizer=AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token=tokenizer.eos_token
def tokenize(prompt):
  result=tokenizer(prompt["text"],padding="max_length",
                   truncation=True,
                   max_length=128)
  result["labels"]=result["input_ids"].copy()
  return result
dataset=dataset.map(tokenize)
print(dataset)
from peft import(LoraConfig,get_peft_model)
config=LoraConfig(r=8,lora_alpha=16,
                  target_modules=["q_proj","v_proj"],
                  lora_dropout=0.1,bias="none",task_type="CAUSAL_LM")
model=get_peft_model(model,config)
model.print_trainable_parameters()
data_collator=DataCollatorForLanguageModeling(
    tokenizer=tokenizer,mlm=False
)
training_args=TrainingArguments(
    output_dir="./outputs",
    num_train_epochs=5,
    per_device_train_batch_size=1,
    learning_rate=2e-4,
    logging_steps=1,
    save_strategy="epoch",
    fp16=True
)
trainer=Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator
)
trainer.train()
model.save_pretrained("tinyllama_adapter")
tokenizer.save_pretrained("tinyllama_adapter")
device=next(model.parameters()).device
prompt="""### Question:
What types of insurance do you offer?

###Answer:
"""
inputs=tokenizer(prompt,return_tensors="pt")
inputs={k: v.to(device) for k,v in inputs.items()}
with torch.no_grad():
  output=model.generate(**inputs,max_new_tokens=100)
print(tokenizer.decode(output[0],skip_special_tokens=True))